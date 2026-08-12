import asyncio
import aiohttp
import json
from typing import List
from fastapi import WebSocket
from config import settings
from models import PlateDetection, KantarPayload

class KantarIntegrationService:
    def __init__(self):
        self.active_websockets: List[WebSocket] = []
        self.event_history: List[KantarPayload] = []

    async def connect_websocket(self, websocket: WebSocket):
        """Kantar Otomasyonu / UI paneli WebSocket bağlantısını kabul eder."""
        await websocket.accept()
        self.active_websockets.append(websocket)
        print(f"[KANTAR INTEGRATION] Yeni WebSocket istemcisi bağlandı. Toplam: {len(self.active_websockets)}")

    def disconnect_websocket(self, websocket: WebSocket):
        """Bağlantısı kesilen istemciyi listeden çıkarır."""
        if websocket in self.active_websockets:
            self.active_websockets.remove(websocket)
            print(f"[KANTAR INTEGRATION] WebSocket istemci ayrıldı. Kalan: {len(self.active_websockets)}")

    async def broadcast_plate_event(self, detection: PlateDetection):
        """
        Okunan plakayı hem WebSocket istemcilerine yayar hem de Kantar Webhook'una POST eder.
        """
        payload = KantarPayload(
            event_type="PLATE_READ_EVENT",
            plate_number=detection.plate_number,
            timestamp=detection.timestamp,
            confidence=detection.confidence,
            camera_id=detection.camera_id,
            image_url=detection.image_url,
            image_base64=detection.image_base64,
            kantar_status="WAITING_FOR_WEIGHING"
        )

        self.event_history.append(payload)

        # 1. WebSocket Broadcast (Canlı yayın yapan kantar ekranına anında bildirim)
        disconnected = []
        msg_json = payload.model_dump_json()

        for ws in self.active_websockets:
            try:
                await ws.send_text(msg_json)
            except Exception as e:
                print(f"[WS BROADCAST HATA] İstemciye erişilemedi: {e}")
                disconnected.append(ws)

        for ws in disconnected:
            self.disconnect_websocket(ws)

        # 2. Webhook Gönderimi (Eğer kantar sisteminin HTTP API'si tanımlıysa)
        if settings.ENABLE_WEBHOOK and settings.KANTAR_WEBHOOK_URL:
            asyncio.create_task(self._send_webhook(payload))

    async def _send_webhook(self, payload: KantarPayload):
        """Kantar otomasyonuna HTTP POST olarak event bildirimi atar."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    settings.KANTAR_WEBHOOK_URL,
                    json=payload.model_dump(),
                    timeout=aiohttp.ClientTimeout(total=3.0)
                ) as resp:
                    if resp.status in (200, 201, 202):
                        print(f"[WEBHOOK BAŞARILI] Kantar'a bildirim iletildi: {payload.plate_number}")
                    else:
                        print(f"[WEBHOOK UYARI] Kantar HTTP Yanıt Kodu: {resp.status}")
        except Exception as e:
            print(f"[WEBHOOK BILGI] Kantar Webhook servisine ulaşılamadı ({settings.KANTAR_WEBHOOK_URL}): {e}")

kantar_service = KantarIntegrationService()
