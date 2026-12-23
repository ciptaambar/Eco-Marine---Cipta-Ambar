"""Pengujian terintegrasi untuk AI Engine, Codec Citra, Caching, CRUD SQLite, dan REST API ASGI."""

import asyncio
import hashlib
import json
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend import database, main
from backend.config import SAMPLES_DIR
from backend.services.ai_engine import EcoMarineAIEngine
from backend.services.image_codec import decode_image_rgb, encode_png_rgb, resize_rgb_bilinear


async def _call_asgi(
    app,
    method: str,
    path: str,
    query_string: str = "",
    headers: List[Tuple[bytes, bytes]] | None = None,
    body: bytes = b"",
) -> Tuple[int, Dict[str, str], bytes]:
    """Menjalankan aplikasi FastAPI langsung lewat protokol ASGI tanpa socket TCP atau httpx."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": headers or [],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }

    sent_body = False
    done_event = asyncio.Event()

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await done_event.wait()
        return {"type": "http.disconnect"}

    status_code = 500
    resp_headers: Dict[str, str] = {}
    resp_chunks: List[bytes] = []

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                done_event.set()

    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(resp_chunks)


def _asgi_multipart(app, path: str, fields: dict, files: dict) -> Tuple[int, Dict[str, str], bytes]:
    boundary = f"----AquaGreenBoundary{uuid.uuid4().hex}"
    chunks = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
        chunks.append(f"{v}\r\n".encode())
    for k, (fname, data, ctype) in files.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{k}"; filename="{fname}"\r\n'.encode()
        )
        chunks.append(f"Content-Type: {ctype}\r\n\r\n".encode())
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    body = b"".join(chunks)

    headers = [
        (b"content-type", f"multipart/form-data; boundary={boundary}".encode()),
        (b"content-length", str(len(body)).encode()),
    ]
    return asyncio.run(_call_asgi(app, "POST", path, headers=headers, body=body))


def _asgi_json(app, method: str, path: str, query_string: str = "", payload: dict | None = None):
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = []
    if payload is not None:
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ]
    return asyncio.run(_call_asgi(app, method, path, query_string=query_string, headers=headers, body=body))


class TestImageCodecAndAI(unittest.TestCase):
    def test_png_roundtrip_and_resize(self) -> None:
        arr = np.zeros((120, 160, 3), dtype=np.uint8)
        arr[:, :, 1] = 140
        arr[:, :, 2] = 180
        arr[30:70, 50:100] = [245, 245, 245]
        raw = encode_png_rgb(arr)
        dec, w, h = decode_image_rgb(raw)
        self.assertEqual((w, h), (160, 120))
        self.assertEqual(dec.shape, (120, 160, 3))
        self.assertTrue(np.array_equal(arr, dec))

        resized = resize_rgb_bilinear(dec, 80)
        self.assertEqual(max(resized.shape[0], resized.shape[1]), 80)

    def test_ai_engine_on_samples(self) -> None:
        engine = EcoMarineAIEngine()
        self.assertGreater(engine.model_size_mb, 0.0)
        expected = {
            "sample_plastic.png": "plastic_debris",
            "sample_ghost_net.png": "ghost_net",
            "sample_oil_spill.png": "oil_spill",
            "sample_organic_algae.png": "organic_foam",
            "sample_clean_water.png": "clean_water",
        }
        for filename, target_cat in expected.items():
            path = SAMPLES_DIR / filename
            if not path.exists():
                continue
            rgb, _, _ = decode_image_rgb(path.read_bytes())
            res = resize_rgb_bilinear(rgb, 320)
            out = engine.detect(res)
            self.assertEqual(
                out["dominant_category"],
                target_cat,
                msg=f"Prediksi meleset pada {filename}: dapat {out['dominant_category']}",
            )
            self.assertGreaterEqual(out["confidence_avg"], 0.45)
            self.assertLessEqual(out["confidence_avg"], 1.0)
            for box in out["detections"]:
                self.assertEqual(len(box["bbox"]), 4)


class TestFastAPIASGI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.test_db = Path(self.tmp_dir.name) / "test_marine.db"
        self.test_upload_dir = Path(self.tmp_dir.name) / "uploads"
        self.test_upload_dir.mkdir(parents=True, exist_ok=True)
        self.orig_db_path = database.DB_PATH
        self.orig_upload_dir = main.UPLOAD_DIR
        database.DB_PATH = self.test_db
        main.UPLOAD_DIR = self.test_upload_dir
        self._orig_defaults = {}
        for fn_name in (
            "get_cached_inference",
            "save_cached_inference",
            "log_telemetry",
            "insert_detection",
            "list_detections",
            "get_detection",
            "update_detection",
            "delete_detection",
            "clear_inference_cache",
            "get_analytics_summary",
        ):
            fn = getattr(database, fn_name)
            self._orig_defaults[fn_name] = fn.__defaults__
            if fn.__defaults__ and isinstance(fn.__defaults__[-1], Path):
                fn.__defaults__ = fn.__defaults__[:-1] + (self.test_db,)
            if fn.__kwdefaults__ and "db_path" in fn.__kwdefaults__:
                fn.__kwdefaults__["db_path"] = self.test_db

        database.init_db(self.test_db)

    def tearDown(self) -> None:
        for fn_name, defs in self._orig_defaults.items():
            fn = getattr(database, fn_name)
            fn.__defaults__ = defs
            if fn.__kwdefaults__ and "db_path" in fn.__kwdefaults__:
                fn.__kwdefaults__["db_path"] = self.orig_db_path
        database.DB_PATH = self.orig_db_path
        main.UPLOAD_DIR = self.orig_upload_dir
        self.tmp_dir.cleanup()

    def test_health_and_config(self) -> None:
        s0, _, b0 = _asgi_json(main.app, "GET", "/")
        self.assertEqual(s0, 200)
        self.assertIn(b"AquaGreen AI", b0)

        s1, _, b1 = _asgi_json(main.app, "GET", "/api/health")
        self.assertEqual(s1, 200)
        self.assertEqual(json.loads(b1)["status"], "ok")

        s2, _, b2 = _asgi_json(main.app, "GET", "/api/config")
        self.assertEqual(s2, 200)
        cfg = json.loads(b2)
        self.assertIn("pollution_classes", cfg)
        self.assertIn("demo_samples", cfg)

    def test_analyze_cache_hit_and_crud_flow(self) -> None:
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        img[:, :] = [24, 120, 145]
        img[70:140, 90:180] = [240, 240, 240]
        png_bytes = encode_png_rgb(img)
        img_hash = hashlib.sha256(png_bytes).hexdigest()

        # 1. Cache Miss
        s1, _, b1 = _asgi_multipart(
            main.app,
            "/api/analyze",
            fields={
                "location": "Pantai Uji Coba",
                "observed_at": "2026-12-14",
                "resolution_mode": "balanced",
                "use_cache": "true",
                "original_size_bytes": str(len(png_bytes) * 5),
                "original_hash": img_hash,
            },
            files={"file": ("uji_plastik.png", png_bytes, "image/png")},
        )
        self.assertEqual(s1, 200)
        body1 = json.loads(b1)
        self.assertFalse(body1["metrics"]["cache_hit"])
        self.assertGreater(body1["metrics"]["bandwidth_saved_pct"], 0)
        created_id = body1["id"]

        # 2a. Zero-upload Cache Hit via /api/analyze-cached
        scache, _, bcache = _asgi_multipart(
            main.app,
            "/api/analyze-cached",
            fields={
                "original_hash": img_hash,
                "filename": "uji_plastik.png",
                "location": "Pantai Uji Coba Zero Upload",
                "observed_at": "2026-12-14",
                "resolution_mode": "balanced",
                "original_size_bytes": str(len(png_bytes) * 5),
            },
            files={},
        )
        self.assertEqual(scache, 200)
        bcache_json = json.loads(bcache)
        self.assertTrue(bcache_json["hit"])
        self.assertTrue(bcache_json["record"]["metrics"]["cache_hit"])

        # 2b. Cache Hit pada unggah ulang identik via /api/analyze
        s2, _, b2 = _asgi_multipart(
            main.app,
            "/api/analyze",
            fields={
                "location": "Pantai Uji Coba Ulang",
                "observed_at": "2026-12-14",
                "resolution_mode": "balanced",
                "use_cache": "true",
                "original_size_bytes": str(len(png_bytes) * 5),
                "original_hash": img_hash,
            },
            files={"file": ("uji_plastik.png", png_bytes, "image/png")},
        )
        self.assertEqual(s2, 200)
        self.assertTrue(json.loads(b2)["metrics"]["cache_hit"])

        # 3. PATCH update & filter
        s3, _, b3 = _asgi_json(
            main.app,
            "PATCH",
            f"/api/detections/{created_id}",
            payload={"verification_status": "Terverifikasi", "notes": "Dikonfirmasi tim lapangan"},
        )
        self.assertEqual(s3, 200)
        self.assertEqual(json.loads(b3)["verification_status"], "Terverifikasi")

        s4, _, b4 = _asgi_json(main.app, "GET", "/api/detections", query_string="search=Pantai%20Uji%20Coba")
        self.assertEqual(s4, 200)
        self.assertGreaterEqual(json.loads(b4)["count"], 2)

        s4b, _, b4b = _asgi_json(main.app, "GET", "/api/detections", query_string="search=Minyak")
        self.assertEqual(s4b, 200)
        self.assertGreaterEqual(json.loads(b4b)["count"], 1)

        # 4. Analytics
        sa, _, ba = _asgi_json(main.app, "GET", "/api/analytics")
        self.assertEqual(sa, 200)
        self.assertGreaterEqual(json.loads(ba)["green_efficiency"]["cache_hits"], 1)

        # 5. Export CSV & JSON
        sc, hc, _ = _asgi_json(main.app, "GET", "/api/export/csv")
        self.assertEqual(sc, 200)
        self.assertIn("text/csv", hc.get("content-type", ""))

        sj, _, bj = _asgi_json(main.app, "GET", "/api/export/json")
        self.assertEqual(sj, 200)
        self.assertIn("records", json.loads(bj))

        # 6. Manual entry & category/severity/date filter
        sm, _, bm = _asgi_json(
            main.app,
            "POST",
            "/api/detections/manual",
            payload={
                "filename": "patroli_test.jpg",
                "location": "Teluk Uji Manual",
                "observed_at": "2026-12-10",
                "dominant_category": "oil_spill",
                "confidence_avg": 0.92,
                "severity": "Kritis",
                "verification_status": "Terverifikasi",
                "notes": "Input manual petugas",
            },
        )
        self.assertEqual(sm, 200)
        manual_id = json.loads(bm)["id"]

        sf, _, bf = _asgi_json(
            main.app,
            "GET",
            "/api/detections",
            query_string="category=oil_spill&severity=Kritis&status=Terverifikasi&date_from=2026-12-09&date_to=2026-12-11",
        )
        self.assertEqual(sf, 200)
        self.assertGreaterEqual(json.loads(bf)["count"], 1)

        # 7. Analyze sample & cache clear
        ss, _, bs = _asgi_multipart(
            main.app,
            "/api/analyze-sample",
            fields={"sample_id": "clean_water", "resolution_mode": "eco", "use_cache": "true"},
            files={},
        )
        self.assertEqual(ss, 200)
        sample_rec = json.loads(bs)
        self.assertEqual(sample_rec["dominant_category"], "clean_water")

        sc_clr, _, bc_clr = _asgi_json(main.app, "POST", "/api/cache/clear")
        self.assertEqual(sc_clr, 200)
        self.assertGreaterEqual(json.loads(bc_clr)["cleared_entries"], 1)

        # 8. Delete & 404 verification
        sd, _, bd = _asgi_json(main.app, "DELETE", f"/api/detections/{created_id}")
        self.assertEqual(sd, 200)
        self.assertTrue(json.loads(bd)["deleted"])

        sd2, _, _ = _asgi_json(main.app, "DELETE", f"/api/detections/{manual_id}")
        self.assertEqual(sd2, 200)

        s404, _, _ = _asgi_json(main.app, "GET", f"/api/detections/{created_id}")
        self.assertEqual(s404, 404)

    def test_sustainable_ai_chat_multiturn_and_rag(self) -> None:
        # 1. Audit telemetri langsung
        s1, _, b1 = _asgi_json(
            main.app,
            "POST",
            "/api/green-chat",
            payload={"message": "Audit efisiensi sistem saat ini", "history": []},
        )
        self.assertEqual(s1, 200)
        d1 = json.loads(b1)
        self.assertIn("Audit Telemetri & Kondisi Data Terkini", d1["reply"])
        self.assertEqual(d1["metrics"]["provider"], "local_slm")
        self.assertGreater(d1["metrics"]["energy_saved_pct"], 99.0)

        # 2. Lokasi spesifik dari database
        s2, _, b2 = _asgi_json(
            main.app,
            "POST",
            "/api/green-chat",
            payload={"message": "Cek kondisi perairan Balikpapan", "history": []},
        )
        self.assertEqual(s2, 200)
        d2 = json.loads(b2)
        self.assertIn("Balikpapan", d2["reply"])

        # 3. Multi-turn follow-up context carryover
        s3, _, b3 = _asgi_json(
            main.app,
            "POST",
            "/api/green-chat",
            payload={"message": "Apa bahaya tumpahan minyak?", "history": []},
        )
        self.assertEqual(s3, 200)
        r3 = json.loads(b3)["reply"]

        s4, _, b4 = _asgi_json(
            main.app,
            "POST",
            "/api/green-chat",
            payload={
                "message": "Penanganannya bagaimana?",
                "history": [
                    {"role": "user", "content": "Apa bahaya tumpahan minyak?"},
                    {"role": "assistant", "content": r3},
                ],
            },
        )
        self.assertEqual(s4, 200)
        d4 = json.loads(b4)
        self.assertIn("oil boom", d4["reply"].lower())
        self.assertIn("Conversation Context Memory", d4["sources"])

        # 4. Pertanyaan umum + utilitas hitung/tanggal
        s5, _, b5 = _asgi_json(
            main.app,
            "POST",
            "/api/green-chat",
            payload={"message": "Apa itu Green Computing dan Sustainable AI?", "history": []},
        )
        self.assertEqual(s5, 200)
        self.assertIn("Green Computing", json.loads(b5)["reply"])

        s6, _, b6 = _asgi_json(
            main.app,
            "POST",
            "/api/green-chat",
            payload={"message": "Berapa 20% dari 500?", "history": []},
        )
        self.assertEqual(s6, 200)
        self.assertIn("100", json.loads(b6)["reply"])

        s7, _, b7 = _asgi_json(
            main.app,
            "POST",
            "/api/green-chat",
            payload={"message": "Hari ini tanggal berapa?", "history": []},
        )
        self.assertEqual(s7, 200)
        self.assertIn("WIB", json.loads(b7)["reply"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
