"""Skema validasi Pydantic untuk API AquaGreen AI."""

from typing import List, Optional
from pydantic import BaseModel, Field


class DetectionBox(BaseModel):
    box_id: str
    category: str
    label_id: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: List[float] = Field(..., min_length=4, max_length=4, description="[x_norm, y_norm, w_norm, h_norm] 0..1")
    color: str
    area_ratio: float = Field(..., ge=0.0, le=1.0)


class GreenMetricsPayload(BaseModel):
    original_bytes: int
    optimized_bytes: int
    bandwidth_saved_bytes: int
    bandwidth_saved_pct: float
    original_dimensions: str
    processed_dimensions: str
    resolution_mode: str
    preprocess_ms: float
    inference_ms: float
    total_ms: float
    cache_hit: bool
    model_name: str
    model_size_mb: float
    quantization: str
    estimated_energy_mwh: float
    baseline_energy_mwh: float
    energy_saved_pct: float
    co2_saved_mg: float


class DetectionRecordOut(BaseModel):
    id: int
    image_hash: str
    filename: str
    image_url: Optional[str] = None
    location: str
    observed_at: str
    dominant_category: str
    dominant_label: str
    confidence_avg: float
    severity: str
    verification_status: str
    notes: str
    detections: List[DetectionBox]
    detection_count: int
    metrics: GreenMetricsPayload
    created_at: str
    updated_at: str


class DetectionUpdateIn(BaseModel):
    location: Optional[str] = Field(None, min_length=1, max_length=160)
    observed_at: Optional[str] = Field(None, min_length=4, max_length=40)
    dominant_category: Optional[str] = None
    severity: Optional[str] = None
    verification_status: Optional[str] = None
    notes: Optional[str] = Field(None, max_length=1000)


class DetectionCreateManualIn(BaseModel):
    filename: str = Field(..., min_length=1, max_length=160)
    location: str = Field(..., min_length=1, max_length=160)
    observed_at: str = Field(..., min_length=4, max_length=40)
    dominant_category: str
    confidence_avg: float = Field(0.85, ge=0.0, le=1.0)
    severity: str = "Sedang"
    verification_status: str = "Belum Diverifikasi"
    notes: str = ""


class ChatTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=4000)


class GreenChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: List[ChatTurn] = Field(default_factory=list)
    provider: str = Field("local_slm", pattern="^(local_slm|ollama|gemini)$")
    model_id: Optional[str] = Field(None, max_length=120)
    api_key: Optional[str] = Field(None, max_length=256)
    ollama_url: Optional[str] = Field("http://127.0.0.1:11434", max_length=240)

