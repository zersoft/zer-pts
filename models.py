from typing import Optional, List
from pydantic import BaseModel, Field
from datetime import datetime

class PlateDetection(BaseModel):
    id: str
    plate_number: str = Field(..., description="Temizlenmiş ve biçimlendirilmiş plaka metni (örn. 34 ABC 789)")
    raw_ocr_text: str = Field(..., description="OCR çıktısının işlenmemiş ilk hali")
    confidence: float = Field(..., description="Okuma doğruluk skoru (0.0 - 1.0)")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    is_valid_tr_plate: bool = Field(default=True, description="Türkiye plaka standartlarına uygun mu?")
    image_url: Optional[str] = None
    image_base64: Optional[str] = None
    bbox: List[int] = Field(default_factory=list, description="[x1, y1, x2, y2] bounding box")
    camera_id: str = Field(default="KANTAR_CAM_1")

class KantarPayload(BaseModel):
    event_type: str = "PLATE_READ_EVENT"
    plate_number: str
    timestamp: str
    confidence: float
    camera_id: str
    image_url: Optional[str] = None
    image_base64: Optional[str] = None
    kantar_status: str = "WAITING_FOR_WEIGHING"  # WAITING_FOR_WEIGHING / IN_WEIGHING / COMPLETED

class ManualReadRequest(BaseModel):
    image_base64: Optional[str] = None
    image_url: Optional[str] = None

class SystemStatus(BaseModel):
    status: str = "running"
    camera_connected: bool = True
    stream_source: str
    total_plates_detected: int = 0
    last_detected_plate: Optional[str] = None
    last_detected_time: Optional[str] = None
    kantar_webhook_enabled: bool = True
