from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io
import numpy as np
from visionguard.core.config import MODEL_NAME
from visionguard.core.detector import ObjectDetector
from visionguard.analytics.traffic import summarize, density_label

app = FastAPI(title="VisionGuard API", version="1.0.0",
              description="Computer vision image detection API")

@app.get("/health")
def health():
    return {"status": "ok", "service": "VisionGuard API"}

@app.post("/detect")
async def detect(file: UploadFile = File(...), confidence: float = 0.35, iou: float = 0.45):
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(status_code=415, detail="Upload JPEG, PNG or WebP.")
    try:
        raw = await file.read()
        if len(raw) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image exceeds 15 MB.")
        image = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
        annotated, detections = ObjectDetector(MODEL_NAME).detect(image, confidence, iou)
        result = summarize(detections)
        return {"summary": result, "density_heuristic": density_label(result["total_objects"]),
                "detections": [d.to_dict() for d in detections]}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Detection failed: {exc}") from exc
