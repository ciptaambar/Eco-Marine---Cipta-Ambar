"""Konfigurasi utama aplikasi AquaGreen AI (Deteksi Polusi Laut Berbasis Green Computing)."""

import os
import tempfile
from pathlib import Path
from typing import Dict, List, TypedDict


class PollutionClassInfo(TypedDict):
    label_id: str
    label_en: str
    color: str
    badge_bg: str
    badge_text: str
    severity_weight: float
    env_impact: str
    mitigation: str


class ResolutionProfileInfo(TypedDict):
    label: str
    max_dim: int
    compute_factor: float


class BenchmarkItem(TypedDict):
    name: str
    size_mb: float
    typical_latency_ms: float
    relative_energy_pct: float
    precision: str


class DemoSampleItem(TypedDict):
    id: str
    filename: str
    title: str
    location: str
    expected_category: str
    description: str


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
_default_data_dir = Path(os.getenv("AQUAGREEN_DATA_DIR", str(BASE_DIR / "data")))
try:
    _default_data_dir.mkdir(parents=True, exist_ok=True)
    _probe = _default_data_dir / ".write_test"
    _probe.write_text("ok", encoding="utf-8")
    _probe.unlink(missing_ok=True)
    DATA_DIR = _default_data_dir
except OSError:
    DATA_DIR = Path(tempfile.gettempdir()) / "aquagreen_data"
    DATA_DIR.mkdir(parents=True, exist_ok=True)

UPLOAD_DIR = DATA_DIR / "uploads"
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
SAMPLES_DIR = FRONTEND_DIR / "samples"
DB_PATH = DATA_DIR / "marine_pollution.db"
INT8_MODEL_PATH = MODELS_DIR / "ecomarine_int8.npz"
ONNX_MODEL_PATH = MODELS_DIR / "yolov8n_marine.onnx"

for _dir in (DATA_DIR, UPLOAD_DIR, MODELS_DIR, SAMPLES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

POLLUTION_CLASSES: Dict[str, PollutionClassInfo] = {
    "plastic_debris": {
        "label_id": "Sampah Plastik",
        "label_en": "Plastic Debris",
        "color": "#D97706",
        "badge_bg": "#FEF3C7",
        "badge_text": "#92400E",
        "severity_weight": 0.72,
        "env_impact": "Risiko fragmentasi menjadi mikroplastik yang tertelan biota laut dan merusak rantai makanan pesisir.",
        "mitigation": "Pembersihan zona akumulasi pesisir dan pelacakan sumber aliran sungai/muara.",
    },
    "ghost_net": {
        "label_id": "Jaring / Alat Tangkap Bekas",
        "label_en": "Derelict Ghost Net",
        "color": "#0284C7",
        "badge_bg": "#E0F2FE",
        "badge_text": "#075985",
        "severity_weight": 0.85,
        "env_impact": "Menyebabkan ghost fishing (menjerat penyu, ikan karang, mamalia laut) serta abrasi terumbu karang.",
        "mitigation": "Penandaan koordinat GPS dan operasi pengangkatan jaring oleh tim konservasi/nelayan.",
    },
    "oil_spill": {
        "label_id": "Tumpahan Minyak / Limbah Permukaan",
        "label_en": "Surface Oil Spill",
        "color": "#DC2626",
        "badge_bg": "#FEE2E2",
        "badge_text": "#991B1B",
        "severity_weight": 1.0,
        "env_impact": "Menghalangi pertukaran oksigen dan penetrasi cahaya matahari, bersifat toksik akut bagi ekosistem pesisir.",
        "mitigation": "Deployment oil boom darurat, penyerapan mekanis, dan investigasi jalur kapal/instalasi terdekat.",
    },
    "organic_foam": {
        "label_id": "Limbah Organik / Busa & Alga",
        "label_en": "Organic Foam & Algal Bloom",
        "color": "#65A30D",
        "badge_bg": "#ECFCCB",
        "badge_text": "#3F6212",
        "severity_weight": 0.55,
        "env_impact": "Indikasi eutrofikasi atau limpasan nutrien berlebih yang memicu penurunan oksigen terlarut (hipoksia).",
        "mitigation": "Pengujian kualitas air (DO, nitrat, fosfat) dan pengendalian limbah domestik/tambak.",
    },
    "clean_water": {
        "label_id": "Perairan Bersih",
        "label_en": "Clean Marine Water",
        "color": "#059669",
        "badge_bg": "#D1FAE5",
        "badge_text": "#065F46",
        "severity_weight": 0.0,
        "env_impact": "Tidak terdeteksi anomali polusi permukaan yang signifikan; ekosistem perairan dalam kondisi baik.",
        "mitigation": "Pertahankan pemantauan berkala sebagai baseline kondisi perairan sehat.",
    },
}

SEVERITY_LEVELS = ("Rendah", "Sedang", "Tinggi", "Kritis")

VERIFICATION_STATUSES = (
    "Belum Diverifikasi",
    "Terverifikasi",
    "Ditindaklanjuti",
    "False Positive",
)

RESOLUTION_PROFILES: Dict[str, ResolutionProfileInfo] = {
    "eco": {
        "label": "Eco 256px (Ultra Hemat Energi)",
        "max_dim": 256,
        "compute_factor": 0.65,
    },
    "balanced": {
        "label": "Balanced 320px (Optimal)",
        "max_dim": 320,
        "compute_factor": 1.0,
    },
    "detail": {
        "label": "Detail 416px (Presisi Tinggi)",
        "max_dim": 416,
        "compute_factor": 1.55,
    },
}

# Konstanta pembanding efisiensi komputasi (metodologi didokumentasikan secara transparan di UI)
EDGE_CPU_WATTS = 15.0           # Estimasi daya edge CPU lokal ringan
CLOUD_GPU_WATTS = 220.0         # Estimasi daya server GPU standar (baseline non-optimasi)
BASELINE_LATENCY_MS = 420.0     # Estimasi latensi pipeline berat YOLOv8x/ResNet FP32 @ 1024px
BASELINE_MODEL_SIZE_MB = 136.7  # Ukuran bobot YOLOv8x FP32 sebagai pembanding atas
NETWORK_MWH_PER_MB = 0.015      # Estimasi energi transmisi data per MB (access + core network)
GRID_CO2_G_PER_KWH = 780.0      # Faktor emisi rata-rata jaringan listrik Indonesia (~0.78 kgCO2e/kWh)

MODEL_BENCHMARK_REFERENCE: List[BenchmarkItem] = [
    {
        "name": "Cache Hit (Deduplikasi SHA-256)",
        "size_mb": 0.0,
        "typical_latency_ms": 0.5,
        "relative_energy_pct": 0.4,
        "precision": "Lookup Hash",
    },
    {
        "name": "EcoMarine-MobileNet-INT8 (Aktif)",
        "size_mb": 0.004,
        "typical_latency_ms": 24.0,
        "relative_energy_pct": 4.2,
        "precision": "INT8 Quantized",
    },
    {
        "name": "MobileNetV3-Small FP32",
        "size_mb": 9.8,
        "typical_latency_ms": 68.0,
        "relative_energy_pct": 21.0,
        "precision": "FP32",
    },
    {
        "name": "YOLOv8n FP32 (640px)",
        "size_mb": 12.6,
        "typical_latency_ms": 145.0,
        "relative_energy_pct": 44.0,
        "precision": "FP32",
    },
    {
        "name": "YOLOv8x Cloud Baseline (1024px)",
        "size_mb": 136.7,
        "typical_latency_ms": 420.0,
        "relative_energy_pct": 100.0,
        "precision": "FP32 Server GPU",
    },
]

DEMO_SAMPLES: List[DemoSampleItem] = [
    {
        "id": "plastic",
        "filename": "sample_plastic.png",
        "title": "Akumulasi Sampah Plastik Pesisir",
        "location": "Pantai Kuta Utara, Bali (-8.718, 115.168)",
        "expected_category": "plastic_debris",
        "description": "Botol PET dan fragmen kantong plastik mengapung di perairan dangkal berombak.",
    },
    {
        "id": "ghost_net",
        "filename": "sample_ghost_net.png",
        "title": "Jaring Ikan Terlantar (Ghost Net)",
        "location": "Selat Lembeh, Sulawesi Utara (1.448, 125.219)",
        "expected_category": "ghost_net",
        "description": "Gumpalan jaring nilon bekas berwarna hijau-oranye yang berpotensi menjerat biota.",
    },
    {
        "id": "oil_spill",
        "filename": "sample_oil_spill.png",
        "title": "Tumpahan Minyak Permukaan",
        "location": "Perairan Balikpapan, Kaltim (-1.276, 116.819)",
        "expected_category": "oil_spill",
        "description": "Lapisan minyak gelap kehitaman membentuk slick pada permukaan laut terbuka.",
    },
    {
        "id": "organic_algae",
        "filename": "sample_organic_algae.png",
        "title": "Ledakan Alga & Busa Organik",
        "location": "Teluk Jakarta Utara (-6.095, 106.842)",
        "expected_category": "organic_foam",
        "description": "Konsentrasi alga hijau-kecokelatan dan busa limbah organik dekat muara.",
    },
    {
        "id": "clean_water",
        "filename": "sample_clean_water.png",
        "title": "Zona Konservasi Perairan Bersih",
        "location": "Taman Nasional Bunaken (1.621, 124.756)",
        "expected_category": "clean_water",
        "description": "Perairan biru-toska jernih bebas kontaminan sebagai titik kontrol sehat.",
    },
]
