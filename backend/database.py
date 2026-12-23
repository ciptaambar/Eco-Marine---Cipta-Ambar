"""Lapisan persistensi SQLite untuk data deteksi polusi laut, cache inferensi, dan telemetri Green AI."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, TypedDict

from .config import DB_PATH, POLLUTION_CLASSES
from .services.green_metrics import compute_green_metrics

WIB = timezone(timedelta(hours=7))


class _SeedSpec(TypedDict):
    days_ago: int
    hash: str
    filename: str
    path: str
    location: str
    cat: str
    conf: float
    sev: str
    status: str
    notes: str
    orig_b: int
    opt_b: int
    inf_ms: float
    cache_hit: bool
    boxes: List[Dict[str, Any]]


def _now_iso() -> str:
    return datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def get_conn(db_path: Path = DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Membuat tabel SQLite jika belum ada dan mengisi data demo awal bila database masih kosong."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_hash TEXT NOT NULL,
                filename TEXT NOT NULL,
                stored_image_path TEXT,
                location TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                dominant_category TEXT NOT NULL,
                confidence_avg REAL NOT NULL,
                severity TEXT NOT NULL,
                verification_status TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                detections_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_detections_category ON detections(dominant_category);
            CREATE INDEX IF NOT EXISTS idx_detections_observed ON detections(observed_at);
            CREATE INDEX IF NOT EXISTS idx_detections_severity ON detections(severity);

            CREATE TABLE IF NOT EXISTS inference_cache (
                cache_key TEXT PRIMARY KEY,
                image_hash TEXT NOT NULL,
                resolution_mode TEXT NOT NULL,
                result_json TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                last_hit_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS telemetry_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                image_hash TEXT NOT NULL,
                cache_hit INTEGER NOT NULL,
                original_bytes INTEGER NOT NULL,
                optimized_bytes INTEGER NOT NULL,
                inference_ms REAL NOT NULL,
                preprocess_ms REAL NOT NULL,
                estimated_energy_mwh REAL NOT NULL,
                baseline_energy_mwh REAL NOT NULL,
                co2_saved_mg REAL NOT NULL,
                dominant_category TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

    seed_initial_data_if_empty(db_path)


def _format_record(row: sqlite3.Row) -> Dict[str, Any]:
    detections_list = json.loads(row["detections_json"])
    metrics_dict = json.loads(row["metrics_json"])
    cat = row["dominant_category"]
    cat_meta = POLLUTION_CLASSES.get(cat, POLLUTION_CLASSES["clean_water"])
    return {
        "id": row["id"],
        "image_hash": row["image_hash"],
        "filename": row["filename"],
        "image_url": row["stored_image_path"],
        "location": row["location"],
        "observed_at": row["observed_at"],
        "dominant_category": cat,
        "dominant_label": cat_meta["label_id"],
        "confidence_avg": row["confidence_avg"],
        "severity": row["severity"],
        "verification_status": row["verification_status"],
        "notes": row["notes"],
        "detections": detections_list,
        "detection_count": len(detections_list),
        "metrics": metrics_dict,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def get_cached_inference(cache_key: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT result_json FROM inference_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if not row:
            return None
        conn.execute(
            "UPDATE inference_cache SET hit_count = hit_count + 1, last_hit_at = ? WHERE cache_key = ?",
            (_now_iso(), cache_key),
        )
        return json.loads(row["result_json"])


def save_cached_inference(
    cache_key: str,
    image_hash: str,
    resolution_mode: str,
    result: Dict[str, Any],
    db_path: Path = DB_PATH,
) -> None:
    now = _now_iso()
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO inference_cache (cache_key, image_hash, resolution_mode, result_json, hit_count, created_at, last_hit_at)
            VALUES (?, ?, ?, ?, 0, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                result_json = excluded.result_json,
                last_hit_at = excluded.last_hit_at
            """,
            (cache_key, image_hash, resolution_mode, json.dumps(result), now, now),
        )


def log_telemetry(
    *,
    event_type: str,
    image_hash: str,
    dominant_category: str,
    metrics: Dict[str, Any],
    db_path: Path = DB_PATH,
) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO telemetry_logs (
                event_type, image_hash, cache_hit, original_bytes, optimized_bytes,
                inference_ms, preprocess_ms, estimated_energy_mwh, baseline_energy_mwh,
                co2_saved_mg, dominant_category, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_type,
                image_hash,
                1 if metrics["cache_hit"] else 0,
                metrics["original_bytes"],
                metrics["optimized_bytes"],
                metrics["inference_ms"],
                metrics["preprocess_ms"],
                metrics["estimated_energy_mwh"],
                metrics["baseline_energy_mwh"],
                metrics["co2_saved_mg"],
                dominant_category,
                _now_iso(),
            ),
        )


def insert_detection(
    *,
    image_hash: str,
    filename: str,
    stored_image_path: Optional[str],
    location: str,
    observed_at: str,
    dominant_category: str,
    confidence_avg: float,
    severity: str,
    verification_status: str,
    notes: str,
    detections: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    now = _now_iso()
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO detections (
                image_hash, filename, stored_image_path, location, observed_at,
                dominant_category, confidence_avg, severity, verification_status,
                notes, detections_json, metrics_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                image_hash,
                filename,
                stored_image_path,
                location,
                observed_at,
                dominant_category,
                round(confidence_avg, 4),
                severity,
                verification_status,
                notes,
                json.dumps(detections),
                json.dumps(metrics),
                now,
                now,
            ),
        )
        new_id = cur.lastrowid
        row = conn.execute("SELECT * FROM detections WHERE id = ?", (new_id,)).fetchone()
        return _format_record(row)


def list_detections(
    *,
    category: Optional[str] = None,
    severity: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    limit: int = 200,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    clauses = ["1=1"]
    params: List[Any] = []

    if category and category != "all":
        clauses.append("dominant_category = ?")
        params.append(category)
    if severity and severity != "all":
        clauses.append("severity = ?")
        params.append(severity)
    if status and status != "all":
        clauses.append("verification_status = ?")
        params.append(status)
    if date_from:
        clauses.append("observed_at >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("observed_at <= ?")
        params.append(date_to)
    if search:
        s_clean = search.strip()
        like = f"%{s_clean}%"
        matched_cats = [
            k
            for k, meta in POLLUTION_CLASSES.items()
            if s_clean.lower() in meta["label_id"].lower()
            or s_clean.lower() in meta["label_en"].lower()
            or s_clean.lower() in k.lower()
        ]
        if matched_cats:
            placeholders = ",".join("?" for _ in matched_cats)
            clauses.append(
                f"(location LIKE ? OR filename LIKE ? OR notes LIKE ? OR severity LIKE ? OR verification_status LIKE ? OR dominant_category IN ({placeholders}))"
            )
            params.extend([like, like, like, like, like, *matched_cats])
        else:
            clauses.append(
                "(location LIKE ? OR filename LIKE ? OR notes LIKE ? OR severity LIKE ? OR verification_status LIKE ?)"
            )
            params.extend([like, like, like, like, like])

    sql = f"SELECT * FROM detections WHERE {' AND '.join(clauses)} ORDER BY observed_at DESC, id DESC LIMIT ?"
    params.append(limit)

    with get_conn(db_path) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
        return [_format_record(r) for r in rows]


def get_detection(record_id: int, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM detections WHERE id = ?", (record_id,)).fetchone()
        return _format_record(row) if row else None


def update_detection(record_id: int, updates: Dict[str, Any], db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    allowed = {"location", "observed_at", "dominant_category", "severity", "verification_status", "notes"}
    clean = {k: v for k, v in updates.items() if k in allowed and v is not None}
    if not clean:
        return get_detection(record_id, db_path)

    clean["updated_at"] = _now_iso()
    sets = ", ".join(f"{k} = ?" for k in clean)
    values = list(clean.values()) + [record_id]

    with get_conn(db_path) as conn:
        conn.execute(f"UPDATE detections SET {sets} WHERE id = ?", tuple(values))
        row = conn.execute("SELECT * FROM detections WHERE id = ?", (record_id,)).fetchone()
        return _format_record(row) if row else None


def delete_detection(record_id: int, db_path: Path = DB_PATH) -> bool:
    with get_conn(db_path) as conn:
        cur = conn.execute("DELETE FROM detections WHERE id = ?", (record_id,))
        return cur.rowcount > 0


def clear_inference_cache(db_path: Path = DB_PATH) -> int:
    with get_conn(db_path) as conn:
        cur = conn.execute("DELETE FROM inference_cache")
        return cur.rowcount


def get_analytics_summary(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Menghitung ringkasan dashboard, tren harian, distribusi kategori, dan efisiensi Green Computing."""
    with get_conn(db_path) as conn:
        rows = conn.execute("SELECT * FROM detections ORDER BY observed_at ASC, id ASC").fetchall()
        tel_rows = conn.execute("SELECT * FROM telemetry_logs ORDER BY id ASC").fetchall()
        cache_count_row = conn.execute("SELECT COUNT(*) AS cnt, COALESCE(SUM(hit_count), 0) AS hits FROM inference_cache").fetchone()

    records = [_format_record(r) for r in rows]

    category_counts = {k: 0 for k in POLLUTION_CLASSES}
    severity_counts = {"Rendah": 0, "Sedang": 0, "Tinggi": 0, "Kritis": 0}
    status_counts: Dict[str, int] = {}
    daily_map: Dict[str, Dict[str, Any]] = {}

    total_objects = 0
    for rec in records:
        cat = rec["dominant_category"]
        category_counts[cat] = category_counts.get(cat, 0) + 1
        sev = rec["severity"]
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
        st = rec["verification_status"]
        status_counts[st] = status_counts.get(st, 0) + 1
        total_objects += rec["detection_count"]

        day = rec["observed_at"][:10]
        if day not in daily_map:
            daily_map[day] = {
                "date": day,
                "total": 0,
                "plastic_debris": 0,
                "ghost_net": 0,
                "oil_spill": 0,
                "organic_foam": 0,
                "clean_water": 0,
                "high_risk": 0,
            }
        daily_map[day]["total"] += 1
        if cat in daily_map[day]:
            daily_map[day][cat] += 1
        if sev in ("Tinggi", "Kritis"):
            daily_map[day]["high_risk"] += 1

    total_runs = len(tel_rows)
    cache_hits = sum(1 for t in tel_rows if t["cache_hit"] == 1)
    total_orig_bytes = sum(t["original_bytes"] for t in tel_rows)
    total_opt_bytes = sum(t["optimized_bytes"] for t in tel_rows)
    total_saved_bytes = max(0, total_orig_bytes - total_opt_bytes)
    avg_latency_ms = round(
        sum(t["inference_ms"] for t in tel_rows) / total_runs, 2
    ) if total_runs else 0.0
    non_cache_latencies = [t["inference_ms"] for t in tel_rows if t["cache_hit"] == 0]
    avg_model_latency_ms = round(
        sum(non_cache_latencies) / len(non_cache_latencies), 2
    ) if non_cache_latencies else 0.0
    total_energy_mwh = round(sum(t["estimated_energy_mwh"] for t in tel_rows), 4)
    total_baseline_mwh = round(sum(t["baseline_energy_mwh"] for t in tel_rows), 4)
    total_co2_saved_mg = round(sum(t["co2_saved_mg"] for t in tel_rows), 2)

    energy_saved_pct = round(
        ((total_baseline_mwh - total_energy_mwh) / total_baseline_mwh) * 100.0
        if total_baseline_mwh > 0
        else 0.0,
        1,
    )
    bandwidth_saved_pct = round(
        (total_saved_bytes / total_orig_bytes) * 100.0 if total_orig_bytes > 0 else 0.0,
        1,
    )
    cache_hit_rate = round((cache_hits / total_runs) * 100.0 if total_runs > 0 else 0.0, 1)

    high_alert_count = severity_counts.get("Tinggi", 0) + severity_counts.get("Kritis", 0)
    polluted_records = sum(
        1 for r in records if r["dominant_category"] != "clean_water"
    )

    return {
        "totals": {
            "total_images": len(records),
            "polluted_images": polluted_records,
            "clean_images": len(records) - polluted_records,
            "total_objects": total_objects,
            "high_alert_areas": high_alert_count,
            "verified_count": status_counts.get("Terverifikasi", 0) + status_counts.get("Ditindaklanjuti", 0),
            "pending_verification": status_counts.get("Belum Diverifikasi", 0),
        },
        "category_distribution": [
            {
                "category": k,
                "label": meta["label_id"],
                "color": meta["color"],
                "count": category_counts.get(k, 0),
                "percentage": round(
                    (category_counts.get(k, 0) / len(records)) * 100.0 if records else 0.0,
                    1,
                ),
            }
            for k, meta in POLLUTION_CLASSES.items()
        ],
        "severity_distribution": severity_counts,
        "status_distribution": status_counts,
        "daily_trend": list(daily_map.values()),
        "green_efficiency": {
            "total_inferences": total_runs,
            "cache_hits": cache_hits,
            "cached_unique_hashes": int(cache_count_row["cnt"]) if cache_count_row else 0,
            "cache_hit_rate_pct": cache_hit_rate,
            "avg_latency_ms": avg_latency_ms,
            "avg_model_latency_ms": avg_model_latency_ms,
            "total_original_mb": round(total_orig_bytes / (1024.0 * 1024.0), 2),
            "total_optimized_mb": round(total_opt_bytes / (1024.0 * 1024.0), 2),
            "total_bandwidth_saved_mb": round(total_saved_bytes / (1024.0 * 1024.0), 2),
            "bandwidth_saved_pct": bandwidth_saved_pct,
            "total_energy_mwh": total_energy_mwh,
            "total_baseline_mwh": total_baseline_mwh,
            "energy_saved_pct": energy_saved_pct,
            "total_co2_saved_mg": total_co2_saved_mg,
        },
    }


def seed_initial_data_if_empty(db_path: Path = DB_PATH) -> None:
    """Mengisi data awal pemantauan pesisir realistis apabila tabel masih kosong."""
    with get_conn(db_path) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        if cnt > 0:
            return

    today = datetime.now(WIB).date()
    seed_specs: List[_SeedSpec] = [
        {
            "days_ago": 6,
            "hash": "seed_001_kuta_plastic",
            "filename": "sample_plastic.png",
            "path": "/samples/sample_plastic.png",
            "location": "Pantai Kuta Utara, Bali (-8.718, 115.168)",
            "cat": "plastic_debris",
            "conf": 0.91,
            "sev": "Tinggi",
            "status": "Terverifikasi",
            "notes": "Konsentrasi botol PET dan kantong plastik terbawa arus pasang pagi.",
            "orig_b": 2_450_000,
            "opt_b": 68_400,
            "inf_ms": 17.4,
            "cache_hit": False,
            "boxes": [
                {"box_id": "det-1", "category": "plastic_debris", "label_id": "Sampah Plastik", "confidence": 0.93, "bbox": [0.16, 0.24, 0.28, 0.26], "color": "#D97706", "area_ratio": 0.0728},
                {"box_id": "det-2", "category": "plastic_debris", "label_id": "Sampah Plastik", "confidence": 0.89, "bbox": [0.55, 0.42, 0.25, 0.29], "color": "#D97706", "area_ratio": 0.0725},
            ],
        },
        {
            "days_ago": 5,
            "hash": "seed_002_lembeh_net",
            "filename": "sample_ghost_net.png",
            "path": "/samples/sample_ghost_net.png",
            "location": "Selat Lembeh, Sulut (1.448, 125.219)",
            "cat": "ghost_net",
            "conf": 0.88,
            "sev": "Tinggi",
            "status": "Ditindaklanjuti",
            "notes": "Jaring nilon hanyut terdeteksi dekat zona terumbu; tim patroli dijadwalkan menarik jaring.",
            "orig_b": 3_120_000,
            "opt_b": 74_200,
            "inf_ms": 19.1,
            "cache_hit": False,
            "boxes": [
                {"box_id": "det-1", "category": "ghost_net", "label_id": "Jaring / Alat Tangkap Bekas", "confidence": 0.88, "bbox": [0.22, 0.21, 0.54, 0.50], "color": "#0284C7", "area_ratio": 0.27},
            ],
        },
        {
            "days_ago": 4,
            "hash": "seed_003_balikpapan_oil",
            "filename": "sample_oil_spill.png",
            "path": "/samples/sample_oil_spill.png",
            "location": "Perairan Balikpapan, Kaltim (-1.276, 116.819)",
            "cat": "oil_spill",
            "conf": 0.94,
            "sev": "Kritis",
            "status": "Ditindaklanjuti",
            "notes": "Lapisan minyak permukaan memanjang 40m; rekomendasi pemasangan oil boom segera.",
            "orig_b": 4_180_000,
            "opt_b": 62_900,
            "inf_ms": 16.8,
            "cache_hit": False,
            "boxes": [
                {"box_id": "det-1", "category": "oil_spill", "label_id": "Tumpahan Minyak / Limbah Permukaan", "confidence": 0.94, "bbox": [0.14, 0.18, 0.68, 0.58], "color": "#DC2626", "area_ratio": 0.3944},
            ],
        },
        {
            "days_ago": 3,
            "hash": "seed_004_jakarta_algae",
            "filename": "sample_organic_algae.png",
            "path": "/samples/sample_organic_algae.png",
            "location": "Teluk Jakarta Utara (-6.095, 106.842)",
            "cat": "organic_foam",
            "conf": 0.84,
            "sev": "Sedang",
            "status": "Terverifikasi",
            "notes": "Busa organik & akumulasi mikroalga pasca hujan deras di muara sungai.",
            "orig_b": 2_890_000,
            "opt_b": 79_100,
            "inf_ms": 18.2,
            "cache_hit": False,
            "boxes": [
                {"box_id": "det-1", "category": "organic_foam", "label_id": "Limbah Organik / Busa & Alga", "confidence": 0.84, "bbox": [0.12, 0.28, 0.72, 0.46], "color": "#65A30D", "area_ratio": 0.3312},
            ],
        },
        {
            "days_ago": 2,
            "hash": "seed_001_kuta_plastic",
            "filename": "kuta_ulang_cache.png",
            "path": "/samples/sample_plastic.png",
            "location": "Pantai Kuta Utara (Uji Deduplikasi)",
            "cat": "plastic_debris",
            "conf": 0.91,
            "sev": "Tinggi",
            "status": "Terverifikasi",
            "notes": "Citra duplikat terdeteksi otomatis oleh SHA-256 Cache (0 komputasi model ulang).",
            "orig_b": 2_450_000,
            "opt_b": 68_400,
            "inf_ms": 0.42,
            "cache_hit": True,
            "boxes": [
                {"box_id": "det-1", "category": "plastic_debris", "label_id": "Sampah Plastik", "confidence": 0.93, "bbox": [0.16, 0.24, 0.28, 0.26], "color": "#D97706", "area_ratio": 0.0728},
                {"box_id": "det-2", "category": "plastic_debris", "label_id": "Sampah Plastik", "confidence": 0.89, "bbox": [0.55, 0.42, 0.25, 0.29], "color": "#D97706", "area_ratio": 0.0725},
            ],
        },
        {
            "days_ago": 1,
            "hash": "seed_005_bunaken_clean",
            "filename": "sample_clean_water.png",
            "path": "/samples/sample_clean_water.png",
            "location": "Taman Nasional Bunaken (1.621, 124.756)",
            "cat": "clean_water",
            "conf": 0.95,
            "sev": "Rendah",
            "status": "Terverifikasi",
            "notes": "Kondisi perairan jernih dan sehat, tidak ada kontaminan mengapung.",
            "orig_b": 2_140_000,
            "opt_b": 54_200,
            "inf_ms": 14.9,
            "cache_hit": False,
            "boxes": [],
        },
        {
            "days_ago": 0,
            "hash": "seed_006_benoa_plastic",
            "filename": "sample_plastic.png",
            "path": "/samples/sample_plastic.png",
            "location": "Pelabuhan Benoa, Bali (-8.745, 115.211)",
            "cat": "plastic_debris",
            "conf": 0.87,
            "sev": "Sedang",
            "status": "Belum Diverifikasi",
            "notes": "Survei rutin drone pesisir pagi hari.",
            "orig_b": 1_950_000,
            "opt_b": 61_500,
            "inf_ms": 16.2,
            "cache_hit": False,
            "boxes": [
                {"box_id": "det-1", "category": "plastic_debris", "label_id": "Sampah Plastik", "confidence": 0.87, "bbox": [0.22, 0.30, 0.32, 0.30], "color": "#D97706", "area_ratio": 0.096},
            ],
        },
    ]

    for item in seed_specs:
        obs_date = (today - timedelta(days=item["days_ago"])).strftime("%Y-%m-%d")
        metrics = compute_green_metrics(
            original_bytes=item["orig_b"],
            optimized_bytes=item["opt_b"],
            orig_w=1920,
            orig_h=1080,
            proc_w=320,
            proc_h=180,
            resolution_mode="balanced",
            preprocess_ms=0.5 if item["cache_hit"] else 4.8,
            inference_ms=item["inf_ms"],
            cache_hit=item["cache_hit"],
            model_name="EcoMarine-MobileNet-INT8",
            model_size_mb=0.0041,
            quantization="INT8",
        )
        insert_detection(
            image_hash=item["hash"],
            filename=item["filename"],
            stored_image_path=item["path"],
            location=item["location"],
            observed_at=obs_date,
            dominant_category=item["cat"],
            confidence_avg=item["conf"],
            severity=item["sev"],
            verification_status=item["status"],
            notes=item["notes"],
            detections=item["boxes"],
            metrics=metrics,
            db_path=db_path,
        )
        log_telemetry(
            event_type="cache_hit" if item["cache_hit"] else "analyze",
            image_hash=item["hash"],
            dominant_category=item["cat"],
            metrics=metrics,
            db_path=db_path,
        )
