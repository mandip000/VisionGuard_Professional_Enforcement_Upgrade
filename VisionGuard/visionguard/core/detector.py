from dataclasses import dataclass, asdict
from typing import Optional
import numpy as np
from PIL import Image
from ultralytics import YOLO
from .config import MODEL_NAME, DEVICE

@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: Optional[int] = None

    def to_dict(self):
        return asdict(self)

class ObjectDetector:
    def __init__(self, model_name=MODEL_NAME, device=DEVICE):
        self.model_name = model_name
        self.device = None if str(device).lower() == "auto" else device
        self.model = YOLO(model_name)

    def _parse(self, result):
        output = []
        boxes = result.boxes
        if boxes is None:
            return output
        coords = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id
        ids = ids.cpu().numpy().astype(int) if ids is not None else [None] * len(classes)
        names = result.names
        for xy, score, cls, track_id in zip(coords, confs, classes, ids):
            label = names.get(int(cls), str(cls)) if isinstance(names, dict) else names[int(cls)]
            output.append(Detection(int(cls), str(label), float(score),
                float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3]),
                None if track_id is None else int(track_id)))
        return output

    def detect(self, image, confidence=0.35, iou=0.45):
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Input image is empty or invalid.")
        result = self.model.predict(image, conf=confidence, iou=iou,
                                    device=self.device, verbose=False)[0]
        return result.plot(), self._parse(result)

    def track(self, frame, confidence=0.35, iou=0.45):
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame is empty or invalid.")
        result = self.model.track(frame, conf=confidence, iou=iou, persist=True,
                                  tracker="bytetrack.yaml", device=self.device,
                                  verbose=False)[0]
        return result.plot(), self._parse(result)

def load_image_rgb(data):
    import io
    if isinstance(data, (bytes, bytearray)):
        image = Image.open(io.BytesIO(data))
    elif hasattr(data, "read"):
        image = Image.open(data)
    else:
        image = Image.open(data)
    return np.asarray(image.convert("RGB"))
