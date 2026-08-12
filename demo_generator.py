import cv2
import numpy as np
import os

def create_sample_plate_image(plate_text: str = "34 ABC 789", output_filename: str = "sample_plate.jpg"):
    """
    Testler için Türkiye plaka formatına uygun sentetik resim oluşturur.
    """
    img = np.zeros((200, 600, 3), dtype=np.uint8)
    img[:] = (240, 240, 240)  # Beyaz zemin

    # Siyah dış çerçeve
    cv2.rectangle(img, (5, 5), (595, 195), (0, 0, 0), 4)

    # TR Mavi Sol Bant
    cv2.rectangle(img, (5, 5), (75, 195), (180, 50, 0), -1)  # Mavi (BGR)
    cv2.putText(img, "TR", (18, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

    # Plaka Metni
    cv2.putText(img, plate_text, (110, 130), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 6)

    cv2.imwrite(output_filename, img)
    print(f"[DEMO] Örnek plaka görseli oluşturuldu: {output_filename}")
    return output_filename

if __name__ == "__main__":
    create_sample_plate_image("34 ABC 789", "sample_34_abc_789.jpg")
    create_sample_plate_image("06 KNT 2026", "sample_06_knt_2026.jpg")
