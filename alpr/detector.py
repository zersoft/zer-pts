import os
import cv2
import numpy as np
from typing import List, Tuple, Dict, Any
from config import settings

class PlateDetector:
    def __init__(self, model_name: str = "yolov8n.pt"):
        self.yolo_model = None
        self.custom_tr_yolo = None
        
        # 1. Özel eğitilmiş Türkiye Plaka Tespiti YOLO modeli (alpr/models/tr_plate_yolov8n.pt)
        custom_model_path = os.path.join(os.path.dirname(__file__), "models", "tr_plate_yolov8n.pt")
        if os.path.exists(custom_model_path):
            try:
                from ultralytics import YOLO
                self.custom_tr_yolo = YOLO(custom_model_path)
                print(f"[YOLO] Türkiye Özel Plaka modeli yüklendi: {custom_model_path}")
            except Exception as e:
                print(f"[YOLO UYARI] Özel Türkiye plaka modeli yüklenemedi: {e}")

        # 2. Standart COCO YOLOv8 modeli (Genel araç tespiti için)
        self._load_yolo(model_name)

    def _load_yolo(self, model_name: str):
        """YOLOv8 standart modelini yükler."""
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO(model_name)
            print(f"[YOLO] Standart model ({model_name}) yüklendi.")
        except Exception as e:
            print(f"[YOLO UYARI] Ultralytics YOLOv8 yüklenemedi ({e}). Görüntü işleme tabanlı plaka tespiti kullanılacak.")

    def detect_plates(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Kamera karesi veya yüklenen görsel üzerinde olası tüm plaka bölgelerini tespit eder.
        Dönüş: [{'bbox': [x1, y1, x2, y2], 'crop': np.ndarray, 'confidence': float}]
        """
        if frame is None or frame.size == 0:
            return []

        h_frame, w_frame = frame.shape[:2]
        detections = []
        seen_bboxes = set()

        # 1. YOL: Özel Türkiye Plaka YOLO Modeli (Doğrudan Plaka Tespiti)
        if self.custom_tr_yolo is not None:
            try:
                results = self.custom_tr_yolo(frame, verbose=False, conf=0.20)
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w_frame, x2), min(h_frame, y2)
                        
                        # Kenar marjı ekle (%3 marj)
                        pad_w = int((x2 - x1) * 0.03)
                        pad_h = int((y2 - y1) * 0.05)
                        mx1 = max(0, x1 - pad_w)
                        my1 = max(0, y1 - pad_h)
                        mx2 = min(w_frame, x2 + pad_w)
                        my2 = min(h_frame, y2 + pad_h)

                        crop_plate = frame[my1:my2, mx1:mx2]
                        if crop_plate.size > 0:
                            abs_bbox = [mx1, my1, mx2, my2]
                            bbox_key = tuple(abs_bbox)
                            if bbox_key not in seen_bboxes:
                                seen_bboxes.add(bbox_key)
                                conf = float(box.conf[0].item())
                                detections.append({
                                    'bbox': abs_bbox,
                                    'crop': crop_plate,
                                    'confidence': max(0.90, conf)
                                })
            except Exception as e:
                print(f"[ÖZEL YOLO TESPİT HATA] {e}")

        # 2. YOL: Standart YOLOv8 Araç Tespiti (Araç içi kontur araması)
        if self.yolo_model is not None:
            try:
                results = self.yolo_model(frame, verbose=False, conf=0.30)
                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0].item())
                        # Araç sınıfları (car, bus, truck, motorcycle)
                        if cls_id in [2, 3, 5, 7]:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(w_frame, x2), min(h_frame, y2)
                            
                            crop_veh = frame[y1:y2, x1:x2]
                            if crop_veh.size > 0:
                                sub_cands = self._detect_plates_by_contours(crop_veh)
                                for sc in sub_cands:
                                    sb = sc['bbox']
                                    abs_bbox = [x1 + sb[0], y1 + sb[1], x1 + sb[2], y1 + sb[3]]
                                    bbox_key = tuple(abs_bbox)
                                    if bbox_key not in seen_bboxes:
                                        seen_bboxes.add(bbox_key)
                                        detections.append({
                                            'bbox': abs_bbox,
                                            'crop': sc['crop'],
                                            'confidence': 0.80
                                        })
            except Exception as e:
                print(f"[YOLO TESPİT HATA] {e}")

        # 3. YOL: Tüm Görsel Üzerinde Çoklu Ölçekli Kontur Tespiti
        contour_detections = self._detect_plates_by_contours(frame)
        for cd in contour_detections:
            bbox_key = tuple(cd['bbox'])
            if bbox_key not in seen_bboxes:
                seen_bboxes.add(bbox_key)
                detections.append(cd)

        # 4. YOL: Tam Görsel Adayı (Doğrudan kırpılmış plaka görselleri için)
        full_key = (0, 0, w_frame, h_frame)
        if full_key not in seen_bboxes:
            detections.append({
                'bbox': [0, 0, w_frame, h_frame],
                'crop': frame,
                'confidence': 0.50
            })

        return detections

    def _detect_plates_by_contours(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Klasik OpenCV renk maskeleme, Blackhat morfolojisi ve Sobel kenar tespiti ile plaka bölgesi arar.
        """
        results = []
        h, w = frame.shape[:2]
        if h < 10 or w < 10:
            return results

        scale = 1.0
        if max(h, w) < 500:
            scale = 500.0 / max(h, w)
            proc_img = cv2.resize(frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        else:
            proc_img = frame.copy()

        h_p, w_p = proc_img.shape[:2]
        gray = cv2.cvtColor(proc_img, cv2.COLOR_BGR2GRAY)

        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        sobelx = cv2.Sobel(blur, cv2.CV_8U, 1, 0, ksize=3)
        _, thresh = cv2.threshold(sobelx, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bh == 0 or bw == 0:
                continue

            aspect_ratio = bw / float(bh)
            area = bw * bh

            if 1.8 <= aspect_ratio <= 7.5 and area >= (w_p * h_p * 0.0005):
                pad_x = int(bw * 0.08)
                pad_y = int(bh * 0.12)

                x1 = max(0, int((x - pad_x) / scale))
                y1 = max(0, int((y - pad_y) / scale))
                x2 = min(w, int((x + bw + pad_x) / scale))
                y2 = min(h, int((y + bh + pad_y) / scale))

                crop = frame[y1:y2, x1:x2]

                if crop.size > 0:
                    results.append({
                        'bbox': [x1, y1, x2, y2],
                        'crop': crop,
                        'confidence': 0.75
                    })

        return results
