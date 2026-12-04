from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
MODEL_NAME = os.getenv("VISIONGUARD_MODEL", "yolo11n.pt")
CONFIDENCE = float(os.getenv("VISIONGUARD_CONFIDENCE", "0.35"))
IOU = float(os.getenv("VISIONGUARD_IOU", "0.45"))
DEVICE = os.getenv("VISIONGUARD_DEVICE", "auto")
DB_PATH = Path(os.getenv("VISIONGUARD_DATABASE", "data/visionguard.db"))
if not DB_PATH.is_absolute():
    DB_PATH = ROOT / DB_PATH
MAX_VIDEO_FRAMES = int(os.getenv("VISIONGUARD_MAX_VIDEO_FRAMES", "1200"))

def ensure_dirs():
    for name in ("data/uploads", "data/processed", "models"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
