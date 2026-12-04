"""Experimental plate-region proposal and OCR; accuracy depends on camera quality."""
import re
import cv2

PLATE_CASCADE = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"

def read_plates(image_bgr):
    """Return plate crop proposals and OCR text where optional Tesseract exists."""
    cascade = cv2.CascadeClassifier(PLATE_CASCADE)
    if cascade.empty():
        return [], "Plate cascade unavailable. Install opencv-contrib-python or use a trained plate detector."
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    regions = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(60, 18))
    found = []
    for x, y, w, h in regions:
        crop = image_bgr[y:y+h, x:x+w]
        text = ""
        try:
            import pytesseract
            raw = pytesseract.image_to_string(crop, config="--psm 7")
            text = re.sub(r"[^A-Z0-9-]", "", raw.upper())
        except Exception:
            pass
        found.append({"bbox": (int(x), int(y), int(w), int(h)), "text": text, "crop": crop})
    return found, None
