import asyncio
import base64
import cv2
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import List

from config import settings
from models import SystemStatus, ManualReadRequest, PlateDetection, KantarPayload
from alpr.stream_processor import StreamProcessor
from kantar_integration import kantar_service

stream_processor = StreamProcessor()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Uygulama başladığında: Plaka tespit olayını Kantar servisine bağla
    def handle_plate_event(detection: PlateDetection):
        asyncio.create_task(kantar_service.broadcast_plate_event(detection))

    stream_processor.add_event_listener(handle_plate_event)

    # Arka planda kamera akış döngüsünü başlat
    task = asyncio.create_task(stream_processor.start_stream_loop())
    yield
    # Uygulama kapanırken
    stream_processor.is_running = False
    await task

app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    lifespan=lifespan
)

# CORS İzinleri (Kantar masaüstü/web uygulamalarının sorunsuz erişebilmesi için)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Statik Dosyalar (Kayıtlı plaka resimleri ve web arayüzü)
app.mount("/captured_plates", StaticFiles(directory=settings.IMAGE_SAVE_DIR), name="captured_plates")
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    """PTS ve Kantar Entegrasyonu Canlı İzleme ve Yönetim Paneli."""
    return FileResponse("static/index.html")

@app.get("/api/status", response_model=SystemStatus)
async def get_system_status():
    """Sistemin çalışma durumunu ve son okunan plaka verilerini döner."""
    return SystemStatus(
        status="active" if stream_processor.is_running else "stopped",
        camera_connected=True,
        stream_source=settings.RTSP_URL,
        total_plates_detected=stream_processor.total_detected_count,
        last_detected_plate=stream_processor.last_read_plate.plate_number if stream_processor.last_read_plate else None,
        last_detected_time=stream_processor.last_read_plate.timestamp if stream_processor.last_read_plate else None,
        kantar_webhook_enabled=settings.ENABLE_WEBHOOK
    )

@app.get("/api/history", response_model=List[KantarPayload])
async def get_history():
    """Kantar sistemine gönderilmiş geçmiş plaka okuma olaylarını listeler."""
    return kantar_service.event_history

@app.post("/api/read-plate", response_model=List[PlateDetection])
async def manual_read_plate(file: UploadFile = File(None), request: ManualReadRequest = None):
    """
    Kantar otomasyonundan gelen istekle görsel üzerinden anlık manuel plaka okuma yapar.
    Sürükle-bırak resim veya Base64 string kabul eder.
    """
    img_np = None

    if file is not None:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    elif request and request.image_base64:
        # Base64 decode
        b64_data = request.image_base64.split(",")[-1]
        img_bytes = base64.b64decode(b64_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_np is None:
        raise HTTPException(status_code=400, detail="Geçerli bir resim dosyası veya base64 verisi sağlanmadı.")

    detections = stream_processor.process_frame(img_np)
    return detections

@app.post("/api/test-trigger")
async def trigger_test_plate(plate_number: str = "34 ZER 2026"):
    """Kantar entegrasyon canlı testleri için simüle plaka bildirimi oluşturur."""
    from datetime import datetime
    import uuid

    mock_detection = PlateDetection(
        id=str(uuid.uuid4())[:8],
        plate_number=plate_number,
        raw_ocr_text=plate_number.replace(" ", ""),
        confidence=0.98,
        timestamp=datetime.now().isoformat(),
        is_valid_tr_plate=True,
        camera_id="TEST_CAM_SIMULATOR"
    )
    await kantar_service.broadcast_plate_event(mock_detection)
    return {"message": "Test plaka bildirimi Kantar servisine yayınlandı.", "plate": plate_number}

@app.websocket("/ws/live")
async def websocket_live_endpoint(websocket: WebSocket):
    """
    Canlı Kamera Yayını (Video Frame) ve Plaka Bildirimleri için WebSocket Endpoint'i.
    Kantar istemcisi buraya bağlanarak canlı izleme yapabilir.
    """
    await kantar_service.connect_websocket(websocket)
    try:
        while True:
            # İstemciden gelen isteği dinle veya canlı kare gönder
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        kantar_service.disconnect_websocket(websocket)
    except Exception as e:
        print(f"[WS HATA] {e}")
        kantar_service.disconnect_websocket(websocket)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
