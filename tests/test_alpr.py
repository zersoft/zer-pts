import pytest
from alpr.ocr import PlateOCREngine
from config import settings

def test_turkish_plate_cleaning():
    # 1. Standart plaka okuma
    formatted, is_valid = PlateOCREngine.clean_and_format_tr_plate("34 ABC 789")
    assert is_valid is True
    assert formatted == "34 ABC 789"

    # 2. Şehir kodunda OCR O -> 0 düzeltmesi
    formatted_o, is_valid_o = PlateOCREngine.clean_and_format_tr_plate("O6 KNT 456")
    assert is_valid_o is True
    assert formatted_o == "06 KNT 456"

    # 3. Boşluksuz plaka formatı
    formatted_nospace, is_valid_nospace = PlateOCREngine.clean_and_format_tr_plate("35ZER100")
    assert is_valid_nospace is True
    assert formatted_nospace == "35 ZER 100"

    # 4. Geçersiz plaka (Şehir kodu 99 olamaz)
    formatted_invalid, is_valid_invalid = PlateOCREngine.clean_and_format_tr_plate("99 XYZ 999")
    assert is_valid_invalid is False

def test_settings_loaded():
    assert settings.APP_NAME is not None
    assert settings.PORT == 8000
