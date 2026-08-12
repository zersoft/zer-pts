import cv2
import time
import asyncio
import base64
import uuid
import os
import re
import numpy as np
from datetime import datetime
from typing import Optional, Callable, Dict, List
from config import settings
from models import PlateDetection
from alpr.detector import PlateDetector
from alpr.ocr import PlateOCREngine

class StreamProcessor:
    def __init__(self):
        self.detector = PlateDetector()
        self.ocr_engine = PlateOCREngine()
        self.is_running = False
        self.last_detected_plates: Dict[str, float] = {}  # {plate_text: timestamp}
        self.event_callbacks: List[Callable[[PlateDetection], None]] = []
        self.latest_frame_base64: Optional[str] = None
        self.total_detected_count = 0
        self.last_read_plate: Optional[PlateDetection] = None

    def add_event_listener(self, callback: Callable[[PlateDetection], None]):
        """Yeni plaka okunduğunda çağrılacak listener ekler."""
        self.event_callbacks.append(callback)

    def _should_process_plate(self, plate_text: str) -> bool:
        """Aynı plakanın cooldown süresi dolmadan tekrar Kantar'a gönderilmesini engeller."""
        now = time.time()
        if plate_text in self.last_detected_plates:
            last_time = self.last_detected_plates[plate_text]
            if (now - last_time) < settings.DEBOUNCE_SECONDS:
                return False

        self.last_detected_plates[plate_text] = now
        expired = [p for p, t in self.last_detected_plates.items() if (now - t) > 60]
        for p in expired:
            del self.last_detected_plates[p]

        return True

    def process_frame(self, frame: np.ndarray) -> List[PlateDetection]:
        """
        Kamera karesini işler, tüm aday bölgeler arasından EN YÜKSEK SKORLU TEK DOĞRU PLAKAYI seçer.
        """
        if frame is None or frame.size == 0:
            return []

        h_img, w_img = frame.shape[:2]

        # En son kareyi JPEG base64'e dönüştür
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
        self.latest_frame_base64 = base64.b64encode(buffer).decode('utf-8')

        plate_regions = self.detector.detect_plates(frame)
        candidate_evaluations = []

        for region in plate_regions:
            crop = region['crop']
            bbox = region['bbox']
            
            formatted_plate, raw_text, ocr_conf, is_valid = self.ocr_engine.read_plate(crop)

            if not formatted_plate or not is_valid:
                continue

            # --- PLAKA KALİTE VE KARAR PUANLAMASI (SCORING MATRIX) ---
            quality_score = 0.0

            # 1. OCR Güven Skoru (0-40 Puan)
            quality_score += ocr_conf * 40.0

            # 2. Sıkı Türkiye Plaka Regex Eşleşmesi (Örn: "34 T 806", "06 TEST 001", "34 ABC 789")
            match_strict = re.match(r'^(0[1-9]|[1-7][0-9]|8[0-1])\s+([A-Z]{1,4})\s+([0-9]{2,5})$', formatted_plate)
            if match_strict:
                city, letters, numbers = match_strict.groups()
                quality_score += 45.0

                # Doğal Metin Eşleşme Bonusu (Aşırı karakter dönüştürmesi yapılmadan okunan metinler)
                raw_clean = re.sub(r'[^A-Z0-9]', '', raw_text.upper())
                fmt_clean = re.sub(r'[^A-Z0-9]', '', formatted_plate.upper())
                if raw_clean == fmt_clean or fmt_clean in raw_clean:
                    quality_score += 30.0

                if len(letters) in [1, 2, 3] or letters == 'TEST':
                    quality_score += 15.0
            else:
                quality_score += 10.0

            # 3. Kırpma Boyutu & Plaka Aspect Ratio (En/Boy Oranı 3.0 - 5.5 olanlar dar plaka kutusudur)
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            if bh > 0:
                aspect = bw / float(bh)
                if 3.0 <= aspect <= 5.5:
                    quality_score += 25.0
                elif 2.0 <= aspect <= 6.5:
                    quality_score += 10.0

            # Görselin tamamı olan adaylara ceza ver (Dar plaka kırpıntıları tercih edilir)
            if bw >= w_img * 0.85 and bh >= h_img * 0.85:
                quality_score -= 30.0

            candidate_evaluations.append({
                'formatted': formatted_plate,
                'raw': raw_text,
                'conf': ocr_conf,
                'is_valid': is_valid,
                'bbox': bbox,
                'crop': crop,
                'score': round(quality_score, 2)
            })

        if not candidate_evaluations:
            return []

        # En yüksek skora sahip adayları sırala
        candidate_evaluations.sort(key=lambda x: x['score'], reverse=True)

        # En yüksek puanlı kazanan adayı seç
        winner = candidate_evaluations[0]
        formatted_plate = winner['formatted']
        raw_text = winner['raw']
        ocr_conf = winner['conf']
        is_valid = winner['is_valid']
        crop = winner['crop']
        bbox = winner['bbox']

        detected_results = []

        if self._should_process_plate(formatted_plate):
            _, crop_buffer = cv2.imencode('.jpg', crop)
            crop_b64 = base64.b64encode(crop_buffer).decode('utf-8')

            img_filename = f"plate_{int(time.time())}_{formatted_plate.replace(' ', '_')}.jpg"
            img_path = os.path.join(settings.IMAGE_SAVE_DIR, img_filename)
            if settings.SAVE_PLATE_IMAGES:
                cv2.imwrite(img_path, crop)

            detection = PlateDetection(
                id=str(uuid.uuid4())[:8],
                plate_number=formatted_plate,
                raw_ocr_text=raw_text,
                confidence=ocr_conf,
                timestamp=datetime.now().isoformat(),
                is_valid_tr_plate=is_valid,
                image_url=f"/captured_plates/{img_filename}" if settings.SAVE_PLATE_IMAGES else None,
                image_base64=f"data:image/jpeg;base64,{crop_b64}",
                bbox=bbox
            )

            self.total_detected_count += 1
            self.last_read_plate = detection
            detected_results.append(detection)

            # Callback'leri tetikle
            for cb in self.event_callbacks:
                try:
                    cb(detection)
                except Exception as e:
                    print(f"[CALLBACK HATA] {e}")

        return detected_results

    def generate_demo_frame(self, counter: int) -> np.ndarray:
        """Kamera bağlı olmadığında bekleme karesi üretir."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(img, (50, 100), (590, 420), (45, 45, 45), -1)
        cv2.rectangle(img, (70, 120), (570, 400), (30, 80, 30), 3)
        cv2.putText(img, "ZER KANTAR OTOMASYON - CANLI KAMERA (BEKLEMEDE)", (80, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(img, "Gorsel yukleyin veya test plakasi gonderin...", (140, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        return img

    async def start_stream_loop(self):
        """Kamera Akışı / Simülasyon döngüsü."""
        self.is_running = True
        print(f"[STREAM] Kamera döngüsü başlatılıyor. Kaynak: {settings.RTSP_URL}")
        frame_counter = 0

        cap = None
        if settings.RTSP_URL != "demo":
            cap = cv2.VideoCapture(settings.RTSP_URL)

        while self.is_running:
            if cap is not None and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    await asyncio.sleep(0.1)
                    continue
                self.process_frame(frame)
            else:
                frame_counter += 1
                frame = self.generate_demo_frame(frame_counter)
                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                self.latest_frame_base64 = base64.b64encode(buffer).decode('utf-8')

            await asyncio.sleep(1.0 / settings.CAMERA_FPS)

        if cap is not None:
            cap.release()
        print("[STREAM] Kamera döngüsü durduruldu.")
