import os
import re
from pydantic import ConfigDict
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    model_config = ConfigDict(env_file=".env", extra="ignore")

    APP_NAME: str = "Zer PTS - Plaka Tanıma & Kantar Entegrasyon Servisi"
    DEBUG: bool = True
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # RTSP ve Kamera Ayarları
    RTSP_URL: str = os.getenv("RTSP_URL", "demo")
    CAMERA_FPS: int = 15
    ROI_CROP: bool = False

    # Tespit & OCR Ayarları
    CONFIDENCE_THRESHOLD: float = 0.40
    OCR_CONFIDENCE_THRESHOLD: float = 0.35
    DEBOUNCE_SECONDS: float = 7.0

    # Kantar Otomasyon Entegrasyonu
    KANTAR_WEBHOOK_URL: str = os.getenv("KANTAR_WEBHOOK_URL", "http://localhost:9000/api/kantar/plate-event")
    ENABLE_WEBHOOK: bool = True

    # Görsel Kayıt Ayarları
    SAVE_PLATE_IMAGES: bool = True
    IMAGE_SAVE_DIR: str = os.path.join(os.path.dirname(__file__), "captured_plates")

    # Türkiye Plaka Format Regex
    TR_PLATE_REGEX: str = r'^(0[1-9]|[1-7][0-9]|8[0-1])\s?[A-Z]{1,3}\s?[0-9]{2,4}$'

settings = Settings()


# Görsel kayıt klasörünü oluştur
if settings.SAVE_PLATE_IMAGES:
    os.makedirs(settings.IMAGE_SAVE_DIR, exist_ok=True)
