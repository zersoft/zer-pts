# Zersoft Plaka Tanıma Sistemi (ZER-PTS) 🚗📸

**ZER-PTS**, kamera akışlarından (RTSP / Demo) ve yüklenen görsellerden otomatik olarak Türkiye plaka standartlarına uygun lisans plakalarını tespit eden, OCR doğrulamasından geçiren ve **KolayKantar / Kantar ERP** sistemlerine gerçek zamanlı (WebSocket & Webhook) bildirim sunan yüksek performanslı Plaka Tanıma Sistemidir.

---

### 🌟 Öne Çıkan Özellikler

- **Özel Eğitilmiş YOLOv8 Motoru:** Türkiye plaka tipolojisine (`06 TEST 001`, `34 T 806`, `06 TEST 06` APP vb.) özel fine-tune edilmiş YOLOv8 nesne tespit modeli.
- **Akıllı Karar Matrisi (Single Winner Scoring):** Aynı kare veya görseldeki adaylar arasından en yüksek doğruluk ve en dar kenarlık skoruna sahip tekil kazanana karar verme.
- **Dış Çerçeve ve Gürültü Süzgeci:** Plaka etrafındaki siyah çerçeve çizgilerini ve QR kod/mühür gürültülerini temizleyen iç kenarlık kırpma (Inner Trimmed Crop).
- **Gerçek Zamanlı Kantar Entegrasyonu:** KolayKantar webhook ve WebSocket canlı izleme arayüzü.
- **Önizleme & Görsel Test Arayüzü:** Canlı video akışı (15 FPS), plaka geçmişi ve sürükle-bırak görsel test paneli.

---

### 📁 Proje Yapısı

```
zer_pts/
├── alpr/
│   ├── detector.py          # YOLOv8 & Kontur tabanlı aday plaka tespiti
│   ├── ocr.py               # EasyOCR, TR plaka regex doğrulaması ve temizleme
│   ├── stream_processor.py   # Kare işleme, skorlama matrisi & debounce
│   └── models/
│       └── tr_plate_yolov8n.pt # Türkiye Plaka Özel YOLOv8 ağırlıkları
├── static/
│   └── index.html           # Modern Web UI & Canlı Takip Paneli
├── config.py                # Sistem ve Kantar Webhook ayarları
├── main.py                  # FastAPI REST API ve WebSocket sunucusu
├── models.py                # Pydantic veri modelleri
├── kantar_integration.py    # Kantar Webhook ve WebSocket yayın servisi
├── requirements.txt         # Python bağımlılıkları
└── tests/                   # Pytest test paketi
```

---

### 🚀 Hızlı Başlangıç

#### 1. Bağımlılıkların Yüklenmesi
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### 2. Testlerin Çalıştırılması
```bash
pytest
```

#### 3. Sunucunun Başlatılması
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Arayüze erişmek için tarayıcınızdan **http://localhost:8000** adresini ziyaret edebilirsiniz.

---

### 📄 Lisans
Bu proje **Zersoft Bilişim & Danışmanlık** bünyesinde geliştirilmiştir. Tüm hakları saklıdır.
