"""Asisten Sustainable AI (EcoMind-SLM-RAG) untuk pertanyaan umum, konservasi laut, & telemetri Green Computing."""

from __future__ import annotations

import ast
import json
import operator
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .. import database
from ..config import EDGE_CPU_WATTS, GRID_CO2_G_PER_KWH, POLLUTION_CLASSES, RESOLUTION_PROFILES

WIB = timezone(timedelta(hours=7))
CLOUD_LLM_BASELINE_MWH = 300.0
OLLAMA_LOCAL_WATTS = 35.0

_HARI_ID = ("Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu")
_BULAN_ID = (
    "", "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
)

_SAFE_BINOPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_SAFE_UNOPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    lowered = re.sub(r"[^a-z0-9\s\-_./%+*()]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def _tokenize(text: str) -> List[str]:
    norm = _normalize_text(text)
    words = [w for w in norm.split(" ") if len(w) >= 2]
    tokens = list(words)
    for i in range(len(words) - 1):
        tokens.append(f"{words[i]}_{words[i + 1]}")
    for w in words:
        if len(w) >= 4:
            for i in range(len(w) - 3):
                tokens.append(f"c:{w[i:i + 4]}")
    return tokens


def _eval_ast_math(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_math(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_ast_math(node.left)
        right = _eval_ast_math(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 20:
            raise ValueError("Pangkat terlalu besar.")
        return float(_SAFE_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNOPS:
        return float(_SAFE_UNOPS[type(node.op)](_eval_ast_math(node.operand)))
    raise ValueError("Ekspresi matematika tidak didukung.")


def _try_math_utility(query: str) -> Optional[str]:
    q_low = query.lower().strip()
    # Tangani pola persentase seperti "20% dari 500"
    pct_match = re.search(r"(\d+(?:[.,]\d+)?)\s*%\s*(?:dari|x|\*)\s*(\d+(?:[.,]\d+)?)", q_low)
    if pct_match:
        p = float(pct_match.group(1).replace(",", "."))
        base = float(pct_match.group(2).replace(",", "."))
        val = (p / 100.0) * base
        val_str = str(int(val)) if val.is_integer() else f"{val:,.4f}".rstrip("0").rstrip(".")
        return f"Hasil perhitungan **{p:g}% dari {base:g}** adalah **{val_str}**."

    # Tangani ekspresi aritmatika ringan: "hitung 25 x 4", "berapa 100 + 50 / 2?"
    cleaned = q_low.replace("x", "*").replace("×", "*").replace("÷", "/").replace(",", ".")
    expr_match = re.search(r"([(\s\d.]+\s*[+\-*/%]\s*[\d.\s+\-*/%()]+)", cleaned)
    if expr_match:
        expr = expr_match.group(1).strip()
        if any(op in expr for op in "+-*/%") and re.search(r"\d", expr):
            try:
                tree = ast.parse(expr, mode="eval")
                res = _eval_ast_math(tree)
                res_str = str(int(res)) if res.is_integer() else f"{res:,.4f}".rstrip("0").rstrip(".")
                return f"Hasil dari `{expr}` adalah **{res_str}**."
            except Exception:
                return None
    return None


def _try_datetime_utility(query: str) -> Optional[str]:
    q_norm = _normalize_text(query)
    if any(
        phrase in q_norm
        for phrase in ("tanggal berapa", "hari ini tanggal", "hari apa sekarang", "jam berapa", "waktu sekarang")
    ):
        now = datetime.now(WIB)
        hari = _HARI_ID[now.weekday()]
        bulan = _BULAN_ID[now.month]
        return (
            f"Saat ini adalah hari **{hari}, {now.day} {bulan} {now.year}**, pukul **{now.strftime('%H:%M')} WIB**.\n\n"
            "Ada yang ingin Anda tanyakan terkait data pemantauan hari ini atau topik lainnya?"
        )
    return None


class EcoMindSemanticIndex:
    """Indeks vektor TF-IDF hibrida (kata + bigram + char n-gram) murni NumPy."""

    def __init__(self, documents: List[Dict[str, Any]]) -> None:
        self.docs = documents
        self.vocab: Dict[str, int] = {}
        doc_tokens: List[List[str]] = []

        for d in documents:
            combined = f"{d['title']} {' '.join(d['patterns'])} {d.get('keywords', '')}"
            toks = _tokenize(combined)
            doc_tokens.append(toks)
            for t in toks:
                if t not in self.vocab:
                    self.vocab[t] = len(self.vocab)

        n_docs = len(documents)
        n_vocab = max(1, len(self.vocab))
        tf = np.zeros((n_docs, n_vocab), dtype=np.float32)

        for i, toks in enumerate(doc_tokens):
            for t in toks:
                tf[i, self.vocab[t]] += 1.0

        df = np.sum(tf > 0, axis=0).astype(np.float32)
        self.idf = np.log((n_docs + 1.0) / (df + 1.0)) + 1.0

        tfidf = np.log1p(tf) * self.idf
        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        self.matrix = tfidf / np.maximum(norms, 1e-6)

    def score_query(self, query: str) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for t in _tokenize(query):
            idx = self.vocab.get(t)
            if idx is not None:
                vec[idx] += 1.0
        if np.sum(vec) == 0:
            return np.zeros(len(self.docs), dtype=np.float32)
        q_tfidf = np.log1p(vec) * self.idf
        q_norm = q_tfidf / max(float(np.linalg.norm(q_tfidf)), 1e-6)
        return self.matrix @ q_norm


KNOWLEDGE_TOPICS: List[Dict[str, Any]] = [
    {
        "id": "greeting",
        "title": "Identitas & Kemampuan EcoMind Sustainable AI",
        "patterns": [
            "halo hai hi selamat pagi siang sore malam permisi",
            "siapa kamu kamu siapa asisten apa ini perkenalkan diri",
            "kamu bisa apa saja bantu apa fitur chat ai",
            "terima kasih makasih thanks oke sip mantap",
        ],
        "keywords": "halo hai asisten ecomind sustainable ai siapa bantu terima kasih",
    },
    {
        "id": "apa_itu_green_computing",
        "title": "Pengertian Umum Green Computing & Sustainable AI",
        "patterns": [
            "apa itu green computing dan sustainable ai",
            "pengertian komputasi hijau ramah lingkungan",
            "kenapa green computing penting di era kecerdasan buatan",
            "contoh penerapan teknologi hijau sehari hari",
        ],
        "keywords": "apa itu green computing komputasi hijau sustainable ai ramah lingkungan",
    },
    {
        "id": "apa_itu_ai",
        "title": "Pengenalan AI, Machine Learning, & Computer Vision",
        "patterns": [
            "apa itu artificial intelligence ai machine learning deep learning",
            "bagaimana cara ai melihat gambar computer vision dan deteksi objek",
            "perbedaan ai biasa dengan generative ai dan slm",
        ],
        "keywords": "apa itu ai kecerdasan buatan machine learning deep learning computer vision llm",
    },
    {
        "id": "cara_kerja_sederhana",
        "title": "Cara Kerja Aplikasi Ini Dengan Bahasa Sederhana",
        "patterns": [
            "jelaskan cara kerja aplikasi ini dengan bahasa sederhana orang awam",
            "analogi sederhana cara aquagreen bekerja dari upload sampai hasil",
            "gimana sih alur aplikasi ini secara singkat dan gampang dipahami",
        ],
        "keywords": "bahasa sederhana awam analogi singkat gampang alur cara kerja aplikasi",
    },
    {
        "id": "climate_change",
        "title": "Perubahan Iklim, Jejak Karbon Digital, & Pemanasan Global",
        "patterns": [
            "apa itu perubahan iklim pemanasan global efek rumah kaca",
            "hubungan penggunaan internet server cloud dengan emisi karbon co2",
            "bagaimana teknologi digital menyumbang emisi karbon",
        ],
        "keywords": "perubahan iklim pemanasan global efek rumah kaca jejak karbon emisi co2",
    },
    {
        "id": "circular_economy",
        "title": "Tips Mengurangi Sampah Plastik & Ekonomi Sirkular (3R)",
        "patterns": [
            "tips mengurangi sampah plastik dalam kehidupan sehari hari",
            "apa itu ekonomi sirkular reduce reuse recycle daur ulang",
            "cara menjaga pantai dan lingkungan tetap bersih dari plastik",
        ],
        "keywords": "tips kurangi sampah plastik sehari hari daur ulang 3r ekonomi sirkular",
    },
    {
        "id": "marine_ecosystem",
        "title": "Ekosistem Laut, Terumbu Karang, Mangrove, & Oksigen Bumi",
        "patterns": [
            "kenapa laut dan ekosistem pesisir penting bagi manusia",
            "peran terumbu karang hutan mangrove dan fitoplankton penghasil oksigen",
            "bagaimana menjaga kelestarian laut indonesia",
        ],
        "keywords": "ekosistem laut terumbu karang mangrove fitoplankton oksigen kelestarian",
    },
    {
        "id": "api_dan_web",
        "title": "Arsitektur Web Aplikasi (Frontend, Backend, REST API, SQLite)",
        "patterns": [
            "apa itu frontend backend rest api dan database sqlite",
            "bagaimana arsitektur teknologi web yang dipakai di proyek ini",
            "kenapa pakai fastapi python dan html css js murni tanpa docker",
        ],
        "keywords": "frontend backend api rest fastapi sqlite html css js arsitektur web",
    },
    {
        "id": "creative_marine",
        "title": "Slogan, Pantun, & Pesan Kampanye Laut Bersih",
        "patterns": [
            "buatkan pantun tentang laut bersih atau lingkungan",
            "buatkan slogan kampanye anti sampah plastik di pantai",
            "kalimat ajakan menjaga kebersihan laut dan green computing",
        ],
        "keywords": "buatkan pantun slogan puisi kampanye ajakan laut bersih",
    },
    {
        "id": "live_audit",
        "title": "Audit Efisiensi Komputasi & Telemetri Aktual",
        "patterns": [
            "audit efisiensi sistem saat ini performa sekarang",
            "berapa total citra dianalisis berapa banyak data sekarang",
            "berapa penghematan bandwidth energi dan co2 saat ini",
            "berapa rata rata latensi dan cache hit rate sekarang",
            "bagaimana kondisi polusi laut dan data kita saat ini",
        ],
        "keywords": "audit telemetri total citra latensi bandwidth hemat energi co2 aktual sekarang",
    },
    {
        "id": "high_risk_locations",
        "title": "Zona Risiko Tinggi / Kritis & Prioritas Lapangan",
        "patterns": [
            "lokasi mana yang paling parah berisiko kritis tinggi",
            "area mana yang butuh penanganan darurat segera",
            "daftar daerah tercemar berat tumpahan minyak kritis",
            "mana lokasi paling berbahaya saat ini",
        ],
        "keywords": "lokasi kritis tinggi parah darurat bahaya prioritas area zona tercemar",
    },
    {
        "id": "verification_status",
        "title": "Status Verifikasi Data & Tindak Lanjut",
        "patterns": [
            "berapa data yang belum diverifikasi menunggu petugas",
            "status verifikasi terverifikasi ditindaklanjuti false positive",
            "bagaimana alur verifikasi hasil deteksi ai",
        ],
        "keywords": "verifikasi belum diverifikasi ditindaklanjuti false positive petugas",
    },
    {
        "id": "int8_architecture",
        "title": "Model Kuantisasi INT8 & Arsitektur Ringan",
        "patterns": [
            "jelaskan kuantisasi int8 model ringan ecomarine mobilenet",
            "kenapa pakai int8 bukan yolov8x atau model besar",
            "berapa ukuran file model bobot dan akurasinya",
            "bagaimana cara kerja deteksi ai dan bounding box tanpa gpu",
            "dukungan onnxruntime yolov8n onnx opsional",
        ],
        "keywords": "int8 kuantisasi model ringan 4.2 kb yolov8 mobilenet cpu gpu onnx akurasi",
    },
    {
        "id": "input_compression",
        "title": "Kompresi & Optimasi Ukuran Citra Pra-Inferensi",
        "patterns": [
            "bagaimana cara kerja kompresi ukuran input citra di browser",
            "kenapa resize 256px 320px 416px eco balanced detail",
            "peran green optimizer js html5 canvas hemat bandwidth",
        ],
        "keywords": "kompresi resize canvas browser 256px 320px 416px eco balanced detail bandwidth",
    },
    {
        "id": "sha256_cache",
        "title": "Smart Caching & Deduplikasi SHA-256",
        "patterns": [
            "bagaimana cara kerja smart cache sha 256 deduplikasi",
            "kenapa cache hit bisa kurang dari 1 ms dan 0 byte unggah",
            "apa itu inference cache sqlite dan cara membersihkan cache",
        ],
        "keywords": "cache sha256 sha-256 hit deduplikasi nol unggah sqlite",
    },
    {
        "id": "energy_formula",
        "title": "Metodologi Penghitungan Energi (mWh) & Jejak Karbon (CO2)",
        "patterns": [
            "bagaimana rumus menghitung energi mwh dan emisi co2",
            "dari mana angka baseline cloud 220w 420ms dan 0.78 kgco2",
            "cara menghitung penghematan karbon green computing",
        ],
        "keywords": "rumus hitung energi mwh co2 karbon watt baseline 220w 15w 0.78",
    },
    {
        "id": "sustainable_vs_cloud_llm",
        "title": "Mengapa EcoMind Lebih Hemat Dibanding Cloud LLM Besar",
        "patterns": [
            "kenapa asisten ini hemat energi dibanding chatgpt atau llm cloud",
            "berapa konsumsi energi chat ai ini per pertanyaan",
            "perbedaan red ai dan green ai dalam pengembangan kecerdasan buatan",
        ],
        "keywords": "red ai green ai llm cloud chatgpt hemat energi slm rag",
    },
    {
        "id": "plastic_debris",
        "title": "Polusi Sampah Plastik & Mitigasi Mikroplastik",
        "patterns": [
            "bahaya sampah plastik laut dan fragmentasi mikroplastik",
            "rekomendasi mitigasi penanganan sampah plastik pesisir",
            "botol pet kantong plastik di pantai",
        ],
        "keywords": "plastik mikroplastik botol kantong sampah pesisir rantai makanan",
    },
    {
        "id": "ghost_net",
        "title": "Jaring Ikan Bekas (Ghost Net) & Pencegahan Ghost Fishing",
        "patterns": [
            "apa bahaya jaring ikan bekas ghost net ghost fishing",
            "dampak alat tangkap terlantar terhadap penyu dan terumbu karang",
            "cara mengatasi penarikan ghost net di laut",
        ],
        "keywords": "ghost net jaring ikan alat tangkap bekas penyu karang",
    },
    {
        "id": "oil_spill",
        "title": "Tumpahan Minyak Permukaan & Penanggulangan Darurat",
        "patterns": [
            "dampak tumpahan minyak permukaan oil spill di laut",
            "prosedur darurat penanganan tumpahan minyak oil boom",
            "kenapa tumpahan minyak selalu masuk kategori risiko kritis",
        ],
        "keywords": "minyak oil spill slick oil boom toksik oksigen darurat",
    },
    {
        "id": "organic_foam",
        "title": "Limbah Organik, Busa, & Ledakan Alga (Eutrofikasi)",
        "patterns": [
            "penyebab ledakan alga algal bloom dan busa limbah organik",
            "apa itu eutrofikasi dan hipoksia penurunan oksigen laut",
            "penanganan limbah domestik tambak nitrat fosfat muara",
        ],
        "keywords": "alga algal bloom busa organik eutrofikasi hipoksia nutrien nitrat fosfat",
    },
    {
        "id": "clean_water",
        "title": "Zona Konservasi Perairan Bersih & Baseline Pemantauan",
        "patterns": [
            "apa fungsi kategori perairan bersih sebagai titik kontrol",
            "bagaimana ai membedakan air bersih berkilau dengan polusi",
        ],
        "keywords": "bersih sehat bunaken kontrol baseline kaustik air jernih",
    },
    {
        "id": "sdgs",
        "title": "Keselarasan Sustainable Development Goals (SDGs)",
        "patterns": [
            "kaitan aplikasi ini dengan sdg 14 sdg 13 sdg 12",
            "manfaat lingkungan konservasi laut dan keberlanjutan jangka panjang",
        ],
        "keywords": "sdg sdgs 14 13 12 life below water climate action konservasi keberlanjutan",
    },
    {
        "id": "uas_presentation",
        "title": "Poin Presentasi UAS, Keterbatasan, & Rencana Pengembangan",
        "patterns": [
            "siapkan poin ringkasan untuk presentasi atau laporan uas",
            "apa keterbatasan kekurangan prototipe ini dan solusinya",
            "rencana pengembangan lanjutan dataset trashcan yolov8n",
        ],
        "keywords": "uas presentasi laporan dosen penguji keterbatasan batasan pengembangan lanjut",
    },
    {
        "id": "app_guide",
        "title": "Panduan Fitur Aplikasi & Ekspor Laporan",
        "patterns": [
            "bagaimana cara menggunakan aplikasi deteksi batch upload",
            "cara edit filter hapus data dan unduh laporan csv json pdf",
        ],
        "keywords": "cara pakai unggah batch edit hapus filter ekspor csv json pdf",
    },
]

_INDEX = EcoMindSemanticIndex(KNOWLEDGE_TOPICS)


def _build_live_snapshot() -> Dict[str, Any]:
    analytics = database.get_analytics_summary()
    records = database.list_detections(limit=200)
    high_risk_records = [r for r in records if r["severity"] in ("Kritis", "Tinggi")]
    pending_records = [r for r in records if r["verification_status"] == "Belum Diverifikasi"]
    return {
        "analytics": analytics,
        "records": records,
        "high_risk_records": high_risk_records,
        "pending_records": pending_records,
    }


def _find_matching_locations(query: str, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    q_norm = _normalize_text(query)
    stop = {
        "pantai", "perairan", "teluk", "selat", "pelabuhan", "zona", "taman", "nasional",
        "bagaimana", "gimana", "kondisi", "status", "data", "cek", "lokasi", "daerah", "wilayah",
        "area", "yang", "apa", "ada", "siapa", "mengapa", "kenapa", "berapa", "mana",
        "utara", "selatan", "timur", "barat", "sekarang", "terbaru", "polusi", "laut",
        "cara", "kerja", "smart", "cache", "sha", "256", "int8", "model", "hemat", "energi",
        "kompresi", "jelaskan", "dampak", "bahaya", "penanganan", "solusi", "sistem", "aplikasi",
        "plastik", "sampah", "minyak", "jaring", "alga", "busa", "bersih", "audit", "efisiensi",
        "uji", "coba", "duplikasi", "deduplikasi", "ulang", "drone", "survei", "rutin",
        "indonesia", "bumi", "hari", "tips", "buatkan", "sederhana",
    }
    q_words = [w for w in q_norm.split(" ") if len(w) >= 4 and w not in stop]
    if not q_words:
        return []

    matched = []
    for rec in records:
        loc_words = set(_normalize_text(rec["location"]).split(" ")) - stop
        if any(w in loc_words for w in q_words):
            matched.append(rec)
    return matched


def _infer_context_topic(history: List[Dict[str, str]]) -> Optional[str]:
    if not history:
        return None
    recent_text = " ".join(turn["content"] for turn in history[-4:])
    norm = _normalize_text(recent_text)
    if any(k in norm for k in ("minyak", "oil spill", "oil boom")):
        return "oil_spill"
    if any(k in norm for k in ("ghost net", "jaring", "ghost fishing")):
        return "ghost_net"
    if any(k in norm for k in ("plastik", "mikroplastik", "botol pet")):
        return "plastic_debris"
    if any(k in norm for k in ("alga", "busa organik", "eutrofikasi", "hipoksia")):
        return "organic_foam"
    if any(k in norm for k in ("int8", "kuantisasi", "yolov8")):
        return "int8_architecture"
    if any(k in norm for k in ("sha 256", "sha256", "cache hit")):
        return "sha256_cache"
    if any(k in norm for k in ("kompresi", "canvas", "resize")):
        return "input_compression"
    if any(k in norm for k in ("mwh", "co2", "karbon", "baseline")):
        return "energy_formula"
    if any(k in norm for k in ("green computing", "komputasi hijau")):
        return "apa_itu_green_computing"
    if any(k in norm for k in ("machine learning", "computer vision", "kecerdasan buatan")):
        return "apa_itu_ai"
    return None


def _render_topic_response(topic_id: str, query: str, snap: Dict[str, Any]) -> Tuple[str, List[str]]:
    a = snap["analytics"]
    t = a["totals"]
    g = a["green_efficiency"]
    records = snap["records"]
    high_risk = snap["high_risk_records"]
    pending = snap["pending_records"]
    q_norm = _normalize_text(query)

    if topic_id == "greeting":
        if any(k in q_norm for k in ("terima kasih", "makasih", "thanks", "sip", "oke")):
            return (
                "Sama-sama! Senang bisa membantu. Anda bebas menanyakan pertanyaan umum seputar AI, lingkungan, teknologi web, perhitungan cepat, maupun kondisi data polusi laut kapan saja.",
                [
                    "Apa itu Green Computing & Sustainable AI?",
                    "Bagaimana kondisi polusi laut saat ini?",
                    "Tips mengurangi sampah plastik sehari-hari",
                ],
            )
        return (
            "Halo! Saya **EcoMind**, asisten AI di AquaGreen AI. Anda bisa mengobrol atau bertanya dengan santai seperti asisten AI pada umumnya.\n\n"
            "Beberapa hal yang bisa langsung Anda tanyakan ke saya:\n"
            "- **Pertanyaan umum & edukasi**: apa itu AI, Green Computing, perubahan iklim, ekosistem laut, cara kerja website/API, hingga tips mengurangi sampah plastik.\n"
            "- **Utilitas cepat**: tanya tanggal/jam saat ini atau hitung matematika sederhana (mis. *\"20% dari 500\"*).\n"
            f"- **Data langsung sistem**: saat ini ada **{t['total_images']} citra** yang dipantau (**{t['high_alert_areas']} berisiko Tinggi/Kritis**) dengan penghematan energi **{g['energy_saved_pct']}%**.",
            [
                "Apa itu Green Computing & Sustainable AI?",
                "Jelaskan cara kerja aplikasi ini dengan bahasa sederhana",
                "Bagaimana kondisi polusi laut saat ini?",
            ],
        )

    if topic_id == "apa_itu_green_computing":
        reply = (
            "**Apa Itu Green Computing & Sustainable AI?**\n\n"
            "Secara sederhana, **Green Computing** adalah cara merancang, memakai, dan mengelola teknologi komputer agar **hemat listrik, minim limbah elektronik, dan ramah lingkungan**.\n\n"
            "Dalam dunia kecerdasan buatan (*Sustainable AI*), ada dua sisi utama:\n"
            "1. **AI untuk Keberlanjutan (*AI for Sustainability*)**: Menggunakan AI untuk menyelesaikan masalah bumi, misalnya mendeteksi sampah plastik, jaring bekas, dan tumpahan minyak di laut.\n"
            "2. **Keberlanjutan dari AI itu sendiri (*Sustainability of AI*)**: Memastikan model AI tidak boros daya—misalnya memilih model berukuran **kilobyte (INT8)** yang bisa jalan di laptop biasa ketimbang memaksa GPU server raksasa terus-menerus.\n\n"
            f"Di aplikasi ini, pendekatan tersebut sudah menghemat **{g['energy_saved_pct']}% energi** dan **{g['bandwidth_saved_pct']}% transfer data**."
        )
        return reply, [
            "Jelaskan cara kerja aplikasi ini dengan bahasa sederhana",
            "Apa hubungannya internet dengan emisi karbon?",
            "Tips mengurangi sampah plastik sehari-hari",
        ]

    if topic_id == "apa_itu_ai":
        reply = (
            "**Mengenal AI, Machine Learning, dan Computer Vision:**\n\n"
            "- **Artificial Intelligence (AI)**: Teknologi yang membuat komputer bisa meniru tugas cerdas manusia (mengenali pola, mengambil keputusan, atau menjawab pertanyaan).\n"
            "- **Machine Learning (ML)**: Cabang AI di mana komputer belajar pola dari data contoh, bukan dari aturan manual satu per satu.\n"
            "- **Computer Vision**: Kemampuan AI untuk *\"melihat\"* dan memahami isi gambar/video—misalnya membedakan mana air laut jernih, botol plastik, atau tumpahan minyak.\n"
            "- **SLM vs LLM**: LLM (*Large Language Model*) berukuran sangat besar dan butuh daya tinggi, sedangkan **SLM (*Small Language Model*)** seperti *EcoMind* dibuat ringkas dan efisien untuk tugas spesifik dengan konsumsi energi sangat kecil."
        )
        return reply, [
            "Jelaskan cara kerja aplikasi ini dengan bahasa sederhana",
            "Apa itu Green Computing & Sustainable AI?",
            "Hemat energi vs LLM cloud?",
        ]

    if topic_id == "cara_kerja_sederhana":
        reply = (
            "**Cara Kerja AquaGreen AI (Penjelasan Bahasa Awam):**\n\n"
            "Bayangkan aplikasi ini seperti **petugas pantai pintar yang sangat hemat listrik**:\n"
            "1. **Foto diperkecil dulu di browser**: Sebelum dikirim, foto besar dikompresi ringan agar cepat diunggah dan hemat kuota internet.\n"
            "2. **Cek apakah foto sudah pernah diperiksa**: Sistem membuat sidik jari unik (`SHA-256`). Kalau foto yang sama dikirim ulang, hasilnya langsung muncul dalam hitungan milidetik tanpa kerja ulang.\n"
            "3. **Deteksi AI ringan**: Model mini (`4,2 KB`) memindai foto dan menandai area polusi (plastik, jaring bekas, minyak, atau alga) lengkap dengan skor keyakinannya.\n"
            "4. **Simpan & Laporkan**: Hasil disimpan di database lokal agar bisa dilihat di grafik, diekspor ke CSV/PDF, atau ditanyakan langsung lewat chat ini."
        )
        return reply, [
            "Bagaimana kondisi polusi laut saat ini?",
            "Buatkan ringkasan untuk presentasi UAS",
            "Lokasi mana yang berisiko Kritis?",
        ]

    if topic_id == "climate_change":
        reply = (
            "**Perubahan Iklim & Jejak Karbon Dunia Digital:**\n\n"
            "- **Perubahan Iklim & Efek Rumah Kaca**: Gas seperti karbon dioksida (CO₂) dan metana menahan panas matahari di atmosfer, menyebabkan suhu bumi naik, es kutub mencair, dan ekosistem laut terganggu (seperti pemutihan terumbu karang).\n"
            "- **Jejak Karbon Digital**: Setiap kali kita mengirim file besar, streaming, atau menjalankan model AI raksasa di *data center*, server mengonsumsi listrik dalam jumlah besar yang sebagian besar masih berasal dari pembangkit fosil.\n"
            "- **Solusi Nyata**: Mengompresi media, memanfaatkan *caching*, dan memakai model AI ringan membantu memangkas emisi `CO2e` langsung dari sisi perangkat lunak."
        )
        return reply, [
            "Apa itu Green Computing & Sustainable AI?",
            "Audit efisiensi sistem saat ini",
            "Pentingnya ekosistem laut bagi bumi",
        ]

    if topic_id == "circular_economy":
        reply = (
            "**Tips Praktis Mengurangi Sampah Plastik & Ekonomi Sirkular (3R):**\n\n"
            "1. **Reduce (Kurangi)**: Biasakan membawa botol minum (*tumbler*), wadah makan, dan tas belanja kain untuk menekan plastik sekali pakai.\n"
            "2. **Reuse (Gunakan Ulang)**: Manfaatkan kembali wadah kaca atau kemasan kokoh sebelum dibuang.\n"
            "3. **Recycle & Ekonomi Sirkular**: Pilah sampah kering (botol PET, kardus, kaleng) dan salurkan ke bank sampah agar kembali menjadi bahan baku, bukan berakhir di sungai dan laut.\n\n"
            "Sebagian besar sampah plastik laut sebenarnya berasal dari daratan yang terbawa aliran sungai menuju pesisir."
        )
        return reply, [
            "Apa bahaya mikroplastik di laut?",
            "Bagaimana kondisi polusi laut saat ini?",
            "Buatkan slogan kampanye laut bersih",
        ]

    if topic_id == "marine_ecosystem":
        reply = (
            "**Mengapa Ekosistem Laut Sangat Vital Bagi Kehidupan?**\n\n"
            "- **Penghasil Oksigen Terbesar**: Fitoplankton di lautan memproduksi lebih dari separuh oksigen yang kita hirup dan menyerap karbon dioksida dalam jumlah raksasa.\n"
            "- **Terumbu Karang & Mangrove**: Menjadi rumah bagi ribuan spesies ikan sekaligus benteng alami pemecah ombak yang melindungi pesisir dari abrasi dan banjir rob.\n"
            "- **Ancaman Utama**: Sampah plastik, *ghost net*, tumpahan minyak, dan limbah nutrien berlebih (*algal bloom*) merusak keseimbangan ini—itulah mengapa pemantauan pesisir yang cepat dan murah sangat dibutuhkan."
        )
        return reply, [
            "Bagaimana kondisi polusi laut saat ini?",
            "Tips mengurangi sampah plastik sehari-hari",
            "Kaitan proyek ini dengan SDGs",
        ]

    if topic_id == "api_dan_web":
        reply = (
            "**Arsitektur Aplikasi Web AquaGreen AI (Sederhana & Tanpa Docker):**\n\n"
            "- **Frontend (`frontend/`)**: Dibangun dengan HTML5, CSS modern, dan JavaScript ES Modules murni (Canvas untuk kompresi & kotak deteksi, SVG untuk grafik interaktif) sehingga super ringan tanpa perlu *bundler* berat.\n"
            "- **Backend (`backend/`)**: Menggunakan **FastAPI (Python)** yang cepat dan ringan untuk melayani halaman web, menjalankan inferensi AI `INT8`, serta menyediakan REST API.\n"
            "- **Database (`SQLite`)**: Tersimpan langsung sebagai satu file lokal (`marine_pollution.db`) tanpa perlu instal server database terpisah atau container Docker."
        )
        return reply, [
            "Jelaskan cara kerja aplikasi ini dengan bahasa sederhana",
            "Bagaimana cara kerja cache SHA-256?",
            "Buatkan ringkasan untuk presentasi UAS",
        ]

    if topic_id == "creative_marine":
        reply = (
            "**Contoh Slogan & Pantun Kampanye Laut Bersih + Green AI:**\n\n"
            "*Slogan:*\n"
            "- **\"Laut Bersih, Komputasi Hemat: Teknologi Cerdas untuk Bumi yang Lestari.\"**\n"
            "- **\"Kurangi Plastik di Pantai, Hemat Energi di Layar.\"**\n\n"
            "*Pantun Penutup Presentasi:*\n"
            "> Pergi berlayar ke Pulau Bunaken,\n"
            "> Airnya jernih terumbu menawan.\n"
            "> Mari wujudkan AI yang efisien,\n"
            "> Jaga samudra demi masa depan."
        )
        return reply, [
            "Buatkan ringkasan untuk presentasi UAS",
            "Tips mengurangi sampah plastik sehari-hari",
            "Apa itu Green Computing & Sustainable AI?",
        ]

    if topic_id == "live_audit":
        cat_lines = "\n".join(
            f"- **{c['label']}**: {c['count']} citra ({c['percentage']}%)"
            for c in a["category_distribution"]
        )
        reply = (
            "Berikut hasil **Audit Telemetri & Kondisi Data Terkini** dari basis data lokal:\n\n"
            f"- **Total Citra & Objek**: **{t['total_images']} citra** dianalisis ({t['total_objects']} objek terdeteksi; {t['polluted_images']} zona tercemar, {t['clean_images']} zona bersih)\n"
            f"- **Efisiensi Input (Kompresi Browser)**: **{g['total_original_mb']} MB** ukuran asli dipangkas menjadi **{g['total_optimized_mb']} MB** (hemat **{g['bandwidth_saved_pct']}%** bandwidth)\n"
            f"- **Kecepatan & Cache**: rata-rata latensi **{g['avg_latency_ms']} ms** (model INT8 tanpa cache: **{g['avg_model_latency_ms']} ms**), dengan **{g['cache_hits']} Cache Hit** dari {g['total_inferences']} eksekusi ({g['cache_hit_rate_pct']}%)\n"
            f"- **Energi & Karbon**: **{g['total_energy_mwh']} mWh** terpakai vs baseline cloud **{g['total_baseline_mwh']} mWh** — menghemat **{g['energy_saved_pct']}%** energi dan menekan **{g['total_co2_saved_mg']} mgCO2e**\n\n"
            "**Sebaran Kategori Terkini:**\n"
            f"{cat_lines}"
        )
        return reply, [
            "Lokasi mana yang berisiko Kritis?",
            "Berapa data yang belum diverifikasi?",
            "Bagaimana rumus energi mWh & CO2 dihitung?",
        ]

    if topic_id == "high_risk_locations":
        if not high_risk:
            return (
                "Saat ini **tidak ada lokasi berstatus Kritis atau Tinggi** di basis data pemantauan. Semua titik berada pada tingkat keparahan Rendah atau Sedang.",
                ["Audit efisiensi sistem saat ini", "Bagaimana cara deteksi gambar baru?"],
            )
        lines = []
        for r in high_risk[:6]:
            cat_meta = POLLUTION_CLASSES.get(r["dominant_category"], {})
            lines.append(
                f"- **[{r['severity']}] {r['location']}** ({r['observed_at']}) — *{r['dominant_label']}* (confidence {round(r['confidence_avg'] * 100)}%, status: `{r['verification_status']}`). Saran: {cat_meta.get('mitigation', '-')}"
            )
        reply = (
            f"Ditemukan **{len(high_risk)} temuan berisiko Tinggi/Kritis** yang perlu menjadi prioritas penanganan lapangan:\n\n"
            + "\n".join(lines)
            + f"\n\nSebagai catatan, terdapat **{len(pending)} laporan** di seluruh sistem yang masih berstatus `Belum Diverifikasi`."
        )
        return reply, [
            "Bagaimana prosedur darurat tumpahan minyak?",
            "Berapa data yang belum diverifikasi?",
            "Buatkan ringkasan untuk presentasi UAS",
        ]

    if topic_id == "verification_status":
        st_dist = a.get("status_distribution", {})
        st_lines = "\n".join(f"- **{k}**: {v} catatan" for k, v in st_dist.items()) or "- Belum ada data."
        pending_list = "\n".join(
            f"- **#{r['id']} {r['location']}** — {r['dominant_label']} ({r['severity']}, {r['observed_at']})"
            for r in pending[:4]
        )
        reply = (
            "**Rekap Status Verifikasi Petugas (Human-in-the-Loop):**\n"
            f"{st_lines}\n\n"
            + (
                f"**Antrean Belum Diverifikasi ({len(pending)} item):**\n{pending_list}\n\n"
                "Anda dapat memverifikasi atau mengoreksi kategori langsung pada tab **Deteksi AI** atau lewat tombol **Edit** di tab **Data**."
                if pending
                else "Seluruh catatan pemantauan saat ini sudah ditinjau/diverifikasi."
            )
        )
        return reply, [
            "Lokasi mana yang berisiko Kritis?",
            "Audit efisiensi sistem saat ini",
            "Cara ekspor laporan CSV dan PDF",
        ]

    if topic_id == "int8_architecture":
        reply = (
            "**Mengapa AquaGreen AI Memakai Kuantisasi INT8 (`EcoMarine-MobileNet-INT8`)?**\n\n"
            "1. **Jejak Memori Super Kecil (~4,2 KB)**: Bobot jaringan MLP (18 fitur spektral-spasial → 64 neuron tersembunyi → 5 kelas) dikuantisasi statis dari `FP32` ke `INT8` (`ecomarine_int8.npz`). Bandingkan dengan model berat cloud seperti *YOLOv8x FP32* (~136,7 MB) atau *YOLOv8n FP32* (~12,6 MB).\n"
            "2. **Ekstraksi Fitur Hemat Komputasi**: Citra diringankan lalu dipindai menggunakan grid spasial `24×24` + *Difference-of-Boxes* lokal dan gradien Sobel/Laplacian tervektorisasi NumPy, tanpa membutuhkan GPU ~220 W.\n"
            "3. **Kecepatan di CPU Lokal (~15 W)**: Latensi aktual rata-rata di sistem Anda saat ini adalah **"
            f"{g['avg_model_latency_ms']} ms** (atau **< 1 ms** bila *Cache Hit*), sekaligus tetap menyediakan adapter opsional `ONNXRuntime` apabila model `YOLOv8n.onnx` ingin dipasang di kemudian hari."
        )
        return reply, [
            "Bagaimana cara kerja kompresi browser?",
            "Bagaimana cara kerja cache SHA-256?",
            "Hemat energi vs LLM cloud?",
        ]

    if topic_id == "input_compression":
        profiles = "\n".join(f"- **{k.capitalize()}**: {v['label']}" for k, v in RESOLUTION_PROFILES.items())
        reply = (
            "**Strategi Kompresi & Optimasi Input Pra-Inferensi (Client-Side):**\n\n"
            "Alih-alih mengirim foto kamera/drone mentah berukuran 2–5 MB langsung ke backend:\n"
            "1. Browser memproses gambar lebih dulu di memori lokal memakai **HTML5 Canvas** (`frontend/js/green-optimizer.js`).\n"
            "2. Dimensi diperkecil secara proporsional sesuai profil energi:\n"
            f"{profiles}\n"
            "3. Pada telemetri Anda saat ini, kompresi input telah memangkas transfer data dari **"
            f"{g['total_original_mb']} MB** menjadi **{g['total_optimized_mb']} MB** (hemat **{g['bandwidth_saved_pct']}%** bandwidth & ruang disk server)."
        )
        return reply, [
            "Bagaimana cara kerja cache SHA-256?",
            "Audit efisiensi sistem saat ini",
            "Jelaskan kuantisasi INT8",
        ]

    if topic_id == "sha256_cache":
        reply = (
            "**Mekanisme Smart SHA-256 Caching & Jalur Nol-Unggah:**\n\n"
            "1. Sebelum gambar dikirim, browser menghitung sidik jari kriptografi **SHA-256** lewat Web Crypto API.\n"
            "2. Frontend memanggil `/api/analyze-cached` hanya dengan mengirim string hash + metadata (0 byte berkas gambar diunggah!).\n"
            "3. Jika hash dan profil resolusi cocok di tabel SQLite `inference_cache`, server langsung mengembalikan hasil tersimpan dalam **< 1 ms** (**0% beban inferensi ulang**).\n"
            f"4. Saat ini terdapat **{g['cached_unique_hashes']} hash unik** tersimpan di cache dengan **{g['cache_hits']} Cache Hit** ({g['cache_hit_rate_pct']}% dari total eksekusi)."
        )
        return reply, [
            "Audit efisiensi sistem saat ini",
            "Bagaimana rumus energi mWh & CO2 dihitung?",
            "Apa itu Green Computing & Sustainable AI?",
        ]

    if topic_id == "energy_formula":
        reply = (
            "**Metodologi Perhitungan Energi (mWh) & Pengurangan Emisi CO₂:**\n\n"
            "- **Energi Aktif Lokal (`mWh`)**:\n"
            f"  `E_lokal = (P_CPU × (t_inferensi_ms / 3.600.000) × 1000) + (MB_teroptimasi × 0,015 mWh/MB)`\n"
            f"  dengan daya rata-rata CPU edge **{EDGE_CPU_WATTS} W** dan transmisi jaringan `0,015 mWh/MB` (bernilai `0` jaringan saat *zero-upload cache hit*).\n"
            "- **Baseline Pembanding (Cloud GPU Non-Optimasi)**:\n"
            "  Server GPU **220 W** memproses citra mentah tanpa kompresi selama **420 ms** (`~25,67 mWh` + transfer ukuran asli).\n"
            f"- **Konversi Karbon (`mgCO2e`)**:\n"
            f"  `CO2_hemat = (E_baseline - E_lokal) × 1e-6 kWh × {GRID_CO2_G_PER_KWH} gCO2e/kWh × 1000`\n"
            f"  Pada sesi basis data Anda, sistem telah menghemat **{g['energy_saved_pct']}%** energi dan **{g['total_co2_saved_mg']} mgCO2e**."
        )
        return reply, [
            "Hemat energi vs LLM cloud?",
            "Buatkan ringkasan untuk presentasi UAS",
            "Audit efisiensi sistem saat ini",
        ]

    if topic_id == "sustainable_vs_cloud_llm":
        reply = (
            "**Mengapa EcoMind Jauh Lebih Hemat Dibanding Cloud LLM Besar?**\n\n"
            "Dalam literatur *Green AI* (Schwartz et al., 2020), **Red AI** mengejar akurasi dengan memperbesar model tanpa batas sehingga boros listrik. Sebaliknya, **EcoMind** memakai pendekatan **Green AI**:\n\n"
            f"- **EcoMind-SLM-RAG Lokal**: Menjawab pertanyaan lewat vektor semantik NumPy + pembacaan SQLite langsung (~0,05 mWh per kueri, < 20 ms) dibandingkan kueri ke Cloud LLM raksasa (~{CLOUD_LLM_BASELINE_MWH:.0f} mWh per kueri — **hemat >99,9% energi**!).\n"
            "- **Fleksibel Opsional**: Jika pengguna butuh penalaran generatif terbuka bebas topik, tombol **Mode AI** menyediakan opsi menyambung ke Ollama lokal atau Gemini API."
        )
        return reply, [
            "Apa itu Green Computing & Sustainable AI?",
            "Kaitan proyek ini dengan SDGs",
            "Buatkan ringkasan untuk presentasi UAS",
        ]

    if topic_id in ("plastic_debris", "ghost_net", "oil_spill", "organic_foam", "clean_water"):
        meta = POLLUTION_CLASSES[topic_id]
        count_in_db = next((c["count"] for c in a["category_distribution"] if c["category"] == topic_id), 0)
        matching_recs = [r for r in records if r["dominant_category"] == topic_id]
        locs = ", ".join(r["location"] for r in matching_recs[:3]) if matching_recs else "Belum tercatat di database"
        action_guide = {
            "plastic_debris": (
                "1. **Pembersihan Terarah**: Kerahkan tim sapu pantai atau perangkap sampah muara (*trash boom*).\n"
                "2. **Pemilahan & Daur Ulang**: Pisahkan plastik PET dan HDPE agar tidak kembali ke aliran air.\n"
                "3. **Pencegahan Hulu**: Evaluasi muara sungai terdekat sebagai sumber masuknya limbah domestik."
            ),
            "ghost_net": (
                "1. **Penandaan Koordinat GPS**: Catat posisi temuan beserta status *Terverifikasi*.\n"
                "2. **Operasi Penarikan Aman**: Libatkan penyelam konservasi/nelayan untuk memotong jaring tanpa merusak terumbu karang.\n"
                "3. **Daur Ulang Nilon**: Salurkan jaring bekas ke program ekonomi sirkular."
            ),
            "oil_spill": (
                "1. **Isolasi Cepat**: Pasang *oil boom* melingkari area *slick* agar tidak menyebar ke pantai/mangrove.\n"
                "2. **Pemulihan Permukaan**: Gunakan *oil skimmer* atau bantalan penyerap (*sorbent pads*).\n"
                "3. **Investigasi Jalur Kapal**: Lacak sumber kebocoran dan perbarui status ke `Ditindaklanjuti`."
            ),
            "organic_foam": (
                "1. **Uji Kualitas Air**: Periksa kadar oksigen terlarut (*DO*), nitrat, dan fosfat.\n"
                "2. **Kontrol Limpasan**: Telusuri pembuangan limbah organik tambak atau drainase domestik.\n"
                "3. **Pemantauan Hipoksia**: Awasi perkembangan *algal bloom* agar tidak memicu kematian biota laut."
            ),
            "clean_water": (
                "1. **Titik Kontrol Baseline**: Jadikan acuan referensi ekosistem perairan sehat.\n"
                "2. **Patroli Berkala**: Pertahankan pengawasan agar bebas kontaminan."
            ),
        }[topic_id]

        if any(k in q_norm for k in ("penanganan", "tangani", "mengatasi", "solusi", "tindakan", "prosedur", "cegah", "mitigasi")):
            reply = (
                f"**Langkah Penanganan & Mitigasi untuk {meta['label_id']}:**\n\n"
                f"{action_guide}\n\n"
                f"Saat ini tercatat **{count_in_db} temuan** kategori ini di basis data (*{locs}*)."
            )
            return reply, [
                "Lokasi mana yang berisiko Kritis?",
                "Kaitan proyek ini dengan SDGs",
                "Audit efisiensi sistem saat ini",
            ]

        extra = {
            "plastic_debris": "Botol PET, kemasan sekali pakai, dan fragmen film plastik memantulkan cahaya tinggi dan rentan terdegradasi sinar UV menjadi mikroplastik.",
            "ghost_net": "Jaring nilon bekas sulit terurai hingga ratusan tahun dan menjerat penyu, ikan karang, serta mamalia laut (*ghost fishing*).",
            "oil_spill": "Lapisan minyak menghambat pertukaran oksigen dan bersifat toksik akut, sehingga diprioritaskan pada status keparahan Tinggi/Kritis.",
            "organic_foam": "Ledakan alga (*algal bloom*) dan busa organik biasanya dipicu limpasan nitrat/fosfat yang menurunkan oksigen terlarut.",
            "clean_water": "Titik kontrol perairan bersih penting sebagai pembanding kondisi ekosistem sehat sekaligus memvalidasi nol alarm palsu.",
        }[topic_id]
        reply = (
            f"**Analisis Kategori: {meta['label_id']} ({meta['label_en']})**\n\n"
            f"- **Karakteristik & Risiko**: {extra}\n"
            f"- **Dampak Ekologis**: {meta['env_impact']}\n"
            f"- **Rekomendasi Penanganan**: {meta['mitigation']}\n"
            f"- **Status di Database Saat Ini**: Tercatat **{count_in_db} temuan** (lokasi tercatat: *{locs}*)."
        )
        return reply, [
            f"Bagaimana langkah penanganan {meta['label_id'].lower()}?",
            "Lokasi mana yang berisiko Kritis?",
            "Audit efisiensi sistem saat ini",
        ]

    if topic_id == "sdgs":
        reply = (
            "**Kontribusi AquaGreen AI terhadap Sustainable Development Goals (SDGs):**\n\n"
            "- **SDG 14 (Life Below Water)**: Pemantauan polusi pesisir yang terjangkau dan cepat ditindaklanjuti.\n"
            "- **SDG 13 (Climate Action)**: Menekan emisi komputasi AI lewat kuantisasi `INT8`, kompresi citra, dan *caching*.\n"
            "- **SDG 12 (Responsible Consumption & Production)**: Menghindari pemborosan sumber daya komputasi dengan profil resolusi adaptif."
        )
        return reply, [
            "Buatkan ringkasan untuk presentasi UAS",
            "Audit efisiensi sistem saat ini",
            "Tips mengurangi sampah plastik sehari-hari",
        ]

    if topic_id == "uas_presentation":
        reply = (
            "**Poin Ringkas untuk Presentasi & Tanya-Jawab UAS:**\n\n"
            "1. **Masalah**: Pemantauan sampah laut berbasis AI sering mengandalkan model berat di cloud GPU (mahal bandwidth & boros energi).\n"
            "2. **Solusi AquaGreen AI**:\n"
            f"   - **Model Ringan**: `EcoMarine-MobileNet-INT8` (**4,2 KB**, latensi rata-rata **{g['avg_model_latency_ms']} ms** di CPU).\n"
            f"   - **Pra-Kompresi Browser**: Memangkas transfer data hingga **{g['bandwidth_saved_pct']}%** sebelum dikirim ke backend.\n"
            f"   - **Smart Cache SHA-256**: Deduplikasi citra identik (< 1 ms, **0% inferensi ulang**).\n"
            f"   - **Hasil Terukur**: Hemat energi hingga **{g['energy_saved_pct']}%** dan **{g['total_co2_saved_mg']} mgCO2e** dibanding baseline GPU cloud.\n"
            "3. **Keterbatasan & Pengembangan Lanjutan**:\n"
            "   - Classifier INT8 bawaan memakai fitur spektral-spasial terkalibrasi dan dilengkapi fitur **Verifikasi Petugas** (*Human-in-the-Loop*).\n"
            "   - Adapter `ONNXRuntime` di `backend/services/ai_engine.py` siap dipasangi model `YOLOv8n-INT8` yang dilatih pada dataset *TrashCan* / *FloatingObjects*."
        )
        return reply, [
            "Buatkan pantun penutup presentasi",
            "Audit efisiensi sistem saat ini",
            "Lokasi mana yang berisiko Kritis?",
        ]

    if topic_id == "app_guide":
        reply = (
            "**Panduan Alur Demonstrasi Aplikasi AquaGreen AI:**\n\n"
            "1. **Tab Deteksi AI**: Unggah foto tunggal atau batch, atau klik salah satu dari 5 sampel drone. Klik ulang sampel yang sama untuk menunjukkan **Cache Hit**.\n"
            "2. **Tab Data**: Gunakan kotak *Kata Kunci* dan filter untuk mencari lokasi, kategori, atau keparahan. Klik **Edit** untuk verifikasi atau **Visual** untuk melihat kotak deteksi.\n"
            "3. **Tab Grafik & Laporan**: Tampilkan 3 grafik SVG interaktif, lalu unduh laporan **CSV / JSON** atau **Cetak / PDF**."
        )
        return reply, [
            "Bagaimana kondisi polusi laut saat ini?",
            "Buatkan ringkasan untuk presentasi UAS",
        ]

    return (
        "Saya siap membantu menjawab pertanyaan umum maupun analisis data di AquaGreen AI.",
        ["Apa itu Green Computing & Sustainable AI?", "Bagaimana kondisi polusi laut saat ini?"],
    )


def _format_location_response(matched: List[Dict[str, Any]]) -> Tuple[str, List[str]]:
    lines = []
    for r in matched[:5]:
        m = r.get("metrics", {})
        cat_meta = POLLUTION_CLASSES.get(r["dominant_category"], {})
        lines.append(
            f"- **#{r['id']} {r['location']}** ({r['observed_at']}) — **{r['dominant_label']}** "
            f"| Confidence: **{round(r['confidence_avg'] * 100, 1)}%** | Keparahan: **{r['severity']}** "
            f"| Status: `{r['verification_status']}` | Latensi: {m.get('inference_ms', 0)} ms "
            f"(hemat bandwidth {m.get('bandwidth_saved_pct', 0)}%)\n"
            f"  *Catatan*: {r['notes'] or '-'} | *Saran*: {cat_meta.get('mitigation', '-')}"
        )
    reply = (
        f"Saya menemukan **{len(matched)} catatan pemantauan** untuk lokasi tersebut:\n\n"
        + "\n".join(lines)
    )
    return reply, [
        "Lokasi mana yang berisiko Kritis?",
        "Audit efisiensi sistem saat ini",
        "Berapa data yang belum diverifikasi?",
    ]


def _build_rag_system_prompt(snap: Dict[str, Any]) -> str:
    a = snap["analytics"]
    t = a["totals"]
    g = a["green_efficiency"]
    top_risks = "; ".join(
        f"{r['location']} ({r['dominant_label']}, {r['severity']})"
        for r in snap["high_risk_records"][:4]
    ) or "Tidak ada"
    return (
        "Anda adalah EcoMind, asisten Sustainable AI berbahasa Indonesia untuk aplikasi AquaGreen AI "
        "(deteksi polusi laut berbasis Green Computing). Jawablah secara alami, ramah, akurat, dan terstruktur "
        "baik untuk pertanyaan umum maupun pertanyaan data pemantauan.\n"
        f"DATA LIVE SQLITE: Total citra={t['total_images']}, objek={t['total_objects']}, "
        f"risiko tinggi/kritis={t['high_alert_areas']}, belum diverifikasi={t['pending_verification']}, "
        f"latensi rata-rata={g['avg_latency_ms']} ms (model INT8={g['avg_model_latency_ms']} ms), "
        f"cache_hits={g['cache_hits']}/{g['total_inferences']} ({g['cache_hit_rate_pct']}%), "
        f"hemat bandwidth={g['bandwidth_saved_pct']}% ({g['total_original_mb']} MB -> {g['total_optimized_mb']} MB), "
        f"hemat energi={g['energy_saved_pct']}%, CO2 dihemat={g['total_co2_saved_mg']} mgCO2e. "
        f"Lokasi risiko tinggi/kritis: {top_risks}."
    )


def _call_ollama(
    message: str, history: List[Dict[str, str]], system_prompt: str, base_url: str, model_id: str
) -> str:
    endpoint = base_url.rstrip("/") + "/api/chat"
    messages = [{"role": "system", "content": system_prompt}]
    for h in history[-6:]:
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": message})

    payload = json.dumps({"model": model_id, "messages": messages, "stream": False}).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("message", {}).get("content", "").strip()


def _call_gemini(
    message: str, history: List[Dict[str, str]], system_prompt: str, api_key: str, model_id: str
) -> str:
    model_name = model_id or "gemini-2.0-flash"
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    )
    contents = []
    for h in history[-6:]:
        role = "model" if h["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": h["content"]}]})
    contents.append({"role": "user", "parts": [{"text": message}]})

    payload = json.dumps(
        {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 700},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates", [])
        if not candidates:
            raise ValueError("Gemini tidak mengembalikan respons kandidat.")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()


def _compute_chat_green_metrics(latency_ms: float, provider: str, model_label: str) -> Dict[str, Any]:
    if provider == "local_slm":
        watts = EDGE_CPU_WATTS
    elif provider == "ollama":
        watts = OLLAMA_LOCAL_WATTS
    else:
        watts = 180.0

    energy_mwh = round(max(0.0001, watts * (latency_ms / 3_600_000.0) * 1000.0), 4)
    if provider == "gemini":
        energy_mwh = round(max(energy_mwh, 45.0), 2)

    saved_mwh = max(0.0, CLOUD_LLM_BASELINE_MWH - energy_mwh)
    energy_saved_pct = round((saved_mwh / CLOUD_LLM_BASELINE_MWH) * 100.0, 2)
    co2_saved_mg = round(saved_mwh * 1e-6 * GRID_CO2_G_PER_KWH * 1000.0, 2)

    return {
        "model_name": model_label,
        "provider": provider,
        "latency_ms": round(latency_ms, 2),
        "energy_mwh": energy_mwh,
        "cloud_llm_baseline_mwh": CLOUD_LLM_BASELINE_MWH,
        "energy_saved_pct": energy_saved_pct,
        "co2_saved_mg": co2_saved_mg,
    }


def answer_sustainable_chat(
    *,
    message: str,
    history: List[Dict[str, str]],
    provider: str = "local_slm",
    model_id: Optional[str] = None,
    api_key: Optional[str] = None,
    ollama_url: str = "http://127.0.0.1:11434",
) -> Dict[str, Any]:
    """Menjawab pertanyaan umum & data pemantauan secara kontekstual dan hemat energi."""
    t0 = time.perf_counter()
    snap = _build_live_snapshot()
    clean_q = message.strip()

    if provider == "ollama":
        target_model = (model_id or "llama3.2:1b").strip()
        try:
            sys_prompt = _build_rag_system_prompt(snap)
            reply_text = _call_ollama(clean_q, history, sys_prompt, ollama_url, target_model)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "reply": reply_text,
                "suggestions": [
                    "Apa itu Green Computing & Sustainable AI?",
                    "Bagaimana kondisi polusi laut saat ini?",
                    "Buatkan ringkasan untuk presentasi UAS",
                ],
                "sources": ["SQLite Live Telemetry", f"Ollama ({target_model})"],
                "metrics": _compute_chat_green_metrics(lat_ms, "ollama", f"Ollama-{target_model}"),
                "fallback_notice": None,
            }
        except Exception as exc:
            fallback_msg = (
                f"Catatan: Ollama di `{ollama_url}` belum aktif/terjangkau ({exc}). "
                "Dialihkan otomatis ke **EcoMind-SLM Lokal**.\n\n"
            )
            res = answer_sustainable_chat(message=clean_q, history=history, provider="local_slm")
            res["reply"] = fallback_msg + res["reply"]
            res["fallback_notice"] = str(exc)
            return res

    if provider == "gemini":
        effective_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not effective_key:
            res = answer_sustainable_chat(message=clean_q, history=history, provider="local_slm")
            res["reply"] = (
                "Catatan: Kunci API Gemini belum diisi, sehingga pertanyaan dijawab oleh **EcoMind-SLM Lokal**.\n\n"
                + res["reply"]
            )
            return res
        target_model = (model_id or "gemini-2.0-flash").strip()
        try:
            sys_prompt = _build_rag_system_prompt(snap)
            reply_text = _call_gemini(clean_q, history, sys_prompt, effective_key, target_model)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "reply": reply_text,
                "suggestions": [
                    "Audit efisiensi sistem saat ini",
                    "Lokasi mana yang berisiko Kritis?",
                    "Buatkan ringkasan untuk presentasi UAS",
                ],
                "sources": ["SQLite Live Telemetry", f"Gemini ({target_model})"],
                "metrics": _compute_chat_green_metrics(lat_ms, "gemini", target_model),
                "fallback_notice": None,
            }
        except Exception as exc:
            res = answer_sustainable_chat(message=clean_q, history=history, provider="local_slm")
            res["reply"] = (
                f"Catatan: Koneksi Gemini API gagal ({exc}). Dialihkan otomatis ke **EcoMind-SLM Lokal**.\n\n"
                + res["reply"]
            )
            res["fallback_notice"] = str(exc)
            return res

    # 1. Utilitas Matematika & Tanggal/Waktu Real-time
    math_ans = _try_math_utility(clean_q)
    if math_ans:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "reply": math_ans,
            "suggestions": [
                "Apa itu Green Computing & Sustainable AI?",
                "Bagaimana kondisi polusi laut saat ini?",
            ],
            "sources": ["EcoMind Safe Math Utility"],
            "metrics": _compute_chat_green_metrics(lat_ms, "local_slm", "EcoMind-SLM-RAG"),
            "fallback_notice": None,
        }

    dt_ans = _try_datetime_utility(clean_q)
    if dt_ans:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "reply": dt_ans,
            "suggestions": [
                "Bagaimana kondisi polusi laut saat ini?",
                "Lokasi mana yang berisiko Kritis?",
            ],
            "sources": ["System Clock (WIB)"],
            "metrics": _compute_chat_green_metrics(lat_ms, "local_slm", "EcoMind-SLM-RAG"),
            "fallback_notice": None,
        }

    # 2. Pencarian Lokasi Spesifik di SQLite
    matched_locations = _find_matching_locations(clean_q, snap["records"])
    if matched_locations:
        reply, suggestions = _format_location_response(matched_locations)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "reply": reply,
            "suggestions": suggestions,
            "sources": ["SQLite Detections Table", "EcoMind-SLM-RAG"],
            "metrics": _compute_chat_green_metrics(lat_ms, "local_slm", "EcoMind-SLM-RAG"),
            "fallback_notice": None,
        }

    # 3. Pencocokan Semantik Pengetahuan Umum + Konteks Percakapan
    q_norm = _normalize_text(clean_q)
    is_short_followup = len(q_norm.split()) <= 6 and any(
        w in q_norm
        for w in (
            "lanjut", "detail", "kenapa", "mengapa", "caranya", "penanganan", "solusi",
            "dampak", "berapa", "itu", "tersebut", "singkat", "contoh", "maksudnya",
        )
    )
    prev_topic = _infer_context_topic(history) if is_short_followup else None

    scores = _INDEX.score_query(clean_q)
    ranked_indices = np.argsort(scores)[::-1]
    top_idx = int(ranked_indices[0])
    top_score = float(scores[top_idx])
    second_idx = int(ranked_indices[1])
    second_score = float(scores[second_idx])

    if prev_topic and top_score < 0.25:
        reply, suggestions = _render_topic_response(prev_topic, clean_q, snap)
        sources = ["Conversation Context Memory", "SQLite Live Telemetry", "EcoMind-SLM-RAG"]
    elif top_score < 0.08:
        a = snap["analytics"]
        t = a["totals"]
        g = a["green_efficiency"]
        reply = (
            f"Saya menangkap pertanyaan Anda tentang *\"{clean_q}\"*.\n\n"
            "Dalam mode **EcoMind-SLM Lokal** (offline & super hemat energi ~0,05 mWh), basis pengetahuan saya berfokus pada **teknologi AI/web, lingkungan & perubahan iklim, konservasi laut, serta data langsung AquaGreen AI** "
            f"(saat ini mencatat **{t['total_images']} citra** dengan penghematan energi **{g['energy_saved_pct']}%**).\n\n"
            "Jika Anda ingin jawaban generatif terbuka untuk topik bebas di luar pengetahuan lokal (seperti pengetahuan umum dunia, esai bebas, atau pemrograman kompleks), Anda cukup klik tombol **Mode AI** di kanan atas panel ini untuk menghubungkan **Ollama Lokal** atau **Gemini API**."
        )
        suggestions = [
            "Apa itu Green Computing & Sustainable AI?",
            "Jelaskan cara kerja aplikasi ini dengan bahasa sederhana",
            "Tips mengurangi sampah plastik sehari-hari",
        ]
        sources = ["EcoMind-SLM-RAG Local Mode"]
    else:
        primary_topic = KNOWLEDGE_TOPICS[top_idx]["id"]
        reply, suggestions = _render_topic_response(primary_topic, clean_q, snap)
        sources = [KNOWLEDGE_TOPICS[top_idx]["title"], "SQLite Live Telemetry"]

        if (
            second_score >= 0.22
            and second_score >= top_score * 0.72
            and KNOWLEDGE_TOPICS[second_idx]["id"] != primary_topic
            and KNOWLEDGE_TOPICS[second_idx]["id"] != "greeting"
        ):
            sec_topic = KNOWLEDGE_TOPICS[second_idx]["id"]
            sec_reply, _ = _render_topic_response(sec_topic, clean_q, snap)
            reply = f"{reply}\n\n---\n\n{sec_reply}"
            sources.append(KNOWLEDGE_TOPICS[second_idx]["title"])

    lat_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "reply": reply,
        "suggestions": suggestions,
        "sources": sources,
        "metrics": _compute_chat_green_metrics(lat_ms, "local_slm", "EcoMind-SLM-RAG"),
        "fallback_notice": None,
    }
