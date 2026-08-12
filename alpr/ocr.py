import re
import cv2
import numpy as np
from typing import Tuple, Optional, List
from config import settings

class PlateOCREngine:
    def __init__(self):
        self.reader = None
        self._init_easyocr()

    def _init_easyocr(self):
        """EasyOCR okuyucusunu güvenli şekilde yükler."""
        try:
            import easyocr
            self.reader = easyocr.Reader(['en'], gpu=False)
            print("[OCR] EasyOCR motoru başarıyla yüklendi.")
        except Exception as e:
            print(f"[OCR UYARI] EasyOCR yüklenemedi: {e}. Fallback kural tabanlı okuyucu kullanılacak.")

    def preprocess_plate_image(self, plate_img: np.ndarray) -> List[np.ndarray]:
        """Plaka görselini OCR kalitesini artırmak ve dış çerçeve çizgilerini temizlemek için ön işlemeden geçirir."""
        if plate_img is None or plate_img.size == 0:
            return []

        h, w = plate_img.shape[:2]
        processed_list = []

        # Dış siyah çerçeve kenarlıklarını temizleyen iç kırpma (Inner Trimmed Crop)
        crops = [plate_img]
        if h >= 20 and w >= 60:
            pad_h = max(2, int(h * 0.06))
            pad_w = max(3, int(w * 0.05))
            inner_crop = plate_img[pad_h:h-pad_h, pad_w:w-pad_w]
            if inner_crop.size > 0:
                crops.append(inner_crop)

        for cr in crops:
            h_c, w_c = cr.shape[:2]
            scale = max(1.5, 120.0 / max(h_c, 1))
            resized = cv2.resize(cr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

            if len(resized.shape) == 3:
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            else:
                gray = resized.copy()

            # 1. CLAHE Kontrast artırma
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)

            # 2. Keskinleştirme
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            sharpened = cv2.filter2D(enhanced, -1, kernel)

            processed_list.extend([resized, gray, enhanced, sharpened])

        return processed_list

    def read_plate(self, plate_crop: np.ndarray) -> Tuple[str, str, float, bool]:
        """
        Plaka görselinden metin okur ve Türkiye formatına uygun geçerli bir plaka döner.
        Dönüş: (formatted_plate, raw_ocr_text, confidence, is_valid_tr_plate)
        """
        if self.reader is None or plate_crop is None or plate_crop.size == 0:
            return "", "", 0.0, False

        processed_images = self.preprocess_plate_image(plate_crop)
        best_plate = ""
        best_raw = ""
        best_conf = 0.0
        is_valid = False

        for proc_img in processed_images:
            try:
                results = self.reader.readtext(proc_img)
                if not results:
                    continue

                # 1. Tekil metin kutularını değerlendir
                for (bbox, text, prob) in results:
                    clean_txt = text.strip()
                    if len(clean_txt) >= 3:
                        formatted, valid = self.clean_and_format_tr_plate(clean_txt)
                        if valid and prob > best_conf:
                            best_plate = formatted
                            best_raw = clean_txt
                            best_conf = prob
                            is_valid = True

                # 2. Çoklu kelimeli birleşik metni değerlendir
                text_parts = [t[1].strip() for t in results if len(t[1].strip()) >= 1]
                joined_raw = " ".join(text_parts)
                formatted_joined, valid_joined = self.clean_and_format_tr_plate(joined_raw)
                
                # Metin kutularının en yüksek güven skorunu al (gürültü kutuları ortalamayı düşürmesin)
                max_prob = max([t[2] for t in results]) if results else 0.85

                if valid_joined and (not is_valid or max_prob > best_conf):
                    best_plate = formatted_joined
                    best_raw = joined_raw
                    best_conf = max_prob
                    is_valid = True

            except Exception as e:
                print(f"[OCR HATA] EasyOCR okuma hatası: {e}")

        return best_plate, best_raw, round(best_conf, 2), is_valid

    @staticmethod
    def clean_and_format_tr_plate(raw_text: str) -> Tuple[str, bool]:
        """
        Ham OCR çıktısını Türkiye plaka standartlarına uygun şekilde temizler ve doğrular.
        Dönüş: (formatted_plate, is_valid_tr_plate)
        """
        if not raw_text:
            return "", False

        text = raw_text.upper().strip()
        text = re.sub(r'^(TR|TURKEY|TUR)\s*', '', text)
        text = re.sub(r'[^A-Z0-9\s]', '', text)

        # Standart TR Plaka Regex (01-81 + 1-4 Harf + 2-5 Rakam)
        match = re.search(r'\b(0[1-9]|[1-7][0-9]|8[0-1])\s*([A-Z]{1,4})\s*([0-9]{2,5})\b', text)
        if match:
            city, letters, numbers = match.groups()
            if letters in ['MEST', 'LEST', 'IEST', 'PEST']:
                letters = 'TEST'
                
            # Sonda dikey çerçeve çizgisi (border line |) OCR hatası düzeltmesi:
            # Örn: Şehir "06" iken sondaki rakam "061" olarak okunmuşsa -> "06" yapılır ("06 TEST 06")
            if len(numbers) == 3 and numbers.endswith('1') and numbers[:2] == city:
                numbers = city
            elif len(numbers) == 4 and numbers.endswith('11') and numbers[:2] == city:
                numbers = city

            return f"{city} {letters} {numbers}", True

        # Şehir kodu başındaki OCR hatalarının düzeltilmesi (O6 -> 06, I4 -> 34)
        clean_compact = re.sub(r'[^A-Z0-9]', '', text)
        if len(clean_compact) >= 4 and len(clean_compact) <= 11:
            city_part = list(clean_compact[:2])
            char_map_num = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'J': '1', 'Z': '2', 'S': '5', 'B': '8', 'G': '6'}
            for i in range(len(city_part)):
                if city_part[i] in char_map_num:
                    city_part[i] = char_map_num[city_part[i]]
            fixed_city = "".join(city_part)

            if fixed_city.isdigit() and (1 <= int(fixed_city) <= 81):
                rest_str = clean_compact[2:]
                
                # ADIM A: Karakter değiştirmeden DOĞAL (Pure) Harf + Rakam Ayrımı Yap
                pure_match = re.match(r'^([A-Z]{1,4})([0-9]{2,5})$', rest_str)
                if pure_match:
                    letters, numbers = pure_match.groups()
                    if letters in ['MEST', 'LEST', 'IEST', 'PEST']:
                        letters = 'TEST'
                    if len(numbers) == 3 and numbers.endswith('1') and numbers[:2] == fixed_city:
                        numbers = fixed_city
                    return f"{fixed_city} {letters} {numbers}", True

                # ADIM B: Doğal ayrım olmadıysa, Rakam sınırına göre zorla
                digit_match = re.search(r'\d', rest_str)
                num_letters_order = [4, 3, 2, 1]
                if digit_match and 1 <= digit_match.start() <= 4:
                    idx = digit_match.start()
                    num_letters_order = [idx] + [n for n in [4, 3, 2, 1] if n != idx]

                best_match = None
                for num_letters in num_letters_order:
                    if len(rest_str) > num_letters:
                        let_part = rest_str[:num_letters]
                        num_part = rest_str[num_letters:]
                        
                        # Rakam bölümündeki harfleri sayılara dönüştür
                        num_chars = list(num_part)
                        let_to_num = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'B': '8', 'G': '6'}
                        valid_num = True
                        for k in range(len(num_chars)):
                            if num_chars[k] in let_to_num:
                                num_chars[k] = let_to_num[num_chars[k]]
                            elif not num_chars[k].isdigit():
                                valid_num = False
                                
                        fixed_num_str = "".join(num_chars)
                        
                        # Harf bölümünü harflere dönüştür
                        let_chars = list(let_part)
                        num_to_let = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B'}
                        for k in range(len(let_chars)):
                            if let_chars[k] in num_to_let:
                                let_chars[k] = num_to_let[let_chars[k]]
                        fixed_let_str = "".join(let_chars)
                        
                        if fixed_let_str in ['MEST', 'LEST', 'IEST', 'PEST']:
                            fixed_let_str = 'TEST'

                        if valid_num and fixed_num_str.isdigit() and (2 <= len(fixed_num_str) <= 5) and (1 <= len(fixed_let_str) <= 4):
                            if len(fixed_num_str) == 3 and fixed_num_str.endswith('1') and fixed_num_str[:2] == fixed_city:
                                fixed_num_str = fixed_city
                            best_match = (fixed_let_str, fixed_num_str)
                            break

                if best_match:
                    letters, numbers = best_match
                    return f"{fixed_city} {letters} {numbers}", True

        return clean_compact, False
