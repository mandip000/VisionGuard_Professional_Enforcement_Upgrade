# VisionGuard — AI Computer Vision & Traffic Analytics

A professional portfolio application for traffic-scene image/video analysis using
Ultralytics YOLO, OpenCV, ByteTrack, Streamlit, FastAPI and SQLite.

## Features
- Image object detection with annotated output and adjustable confidence/IoU.
- Video processing and multi-object tracking with ByteTrack IDs.
- Browser live-camera detection through Streamlit-WebRTC (local camera permissions required).
- Experimental number-plate region proposals and optional Tesseract OCR.
- Approximate speed estimation from track motion after manual pixels/metre calibration.
- Demo vehicle-owner registry, pending-review violation queue and configurable fine amounts.
- Optional SMTP owner email notifications after a record is approved.
- Configurable traffic-office address, map link and payment instructions.
- Vehicle/person counts and class-level summaries.
- Detection-center heatmap for image analysis.
- Count-based traffic-density heuristic (not calibrated traffic engineering).
- SQLite history, CSV export and PDF summary report.
- FastAPI health and image-detection endpoints.
- Pytest suite, GitHub Actions CI and Docker Compose.

## Quick start (Windows PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```
If activation is blocked, use `\.venv\Scripts\python.exe -m pip install -r requirements.txt`
and `\.venv\Scripts\python.exe -m streamlit run app.py`.

The default model is `yolo11n.pt`. On first inference, Ultralytics may download model
weights; an internet connection is required unless the weights are already cached. Live camera support installs with the added `streamlit-webrtc` and `av` dependencies. Browser camera access is required.
CPU inference is supported. NVIDIA GPU acceleration depends on installing a compatible
PyTorch/CUDA build for the local machine.

## FastAPI
In another terminal:
```powershell
uvicorn visionguard.api.main:app --reload
```
Open http://127.0.0.1:8000/docs and http://127.0.0.1:8000/health.

## Tests
```powershell
pytest -q
```

## Docker
```bash
docker compose up --build
```
Dashboard: http://localhost:8501
API: http://localhost:8000/docs

## Structure
- `visionguard/core`: detector, configuration, video processing
- `visionguard/analytics`: traffic summaries and heatmaps
- `visionguard/database`: SQLite repository
- `visionguard/api`: FastAPI endpoints
- `visionguard/dashboard`: Streamlit UI
- `tests`: automated unit tests

## Live enforcement prototype setup

- Open **Live Monitoring**, allow camera access, set the local speed limit and calibrate pixels per metre for the camera's road plane.
- Live vehicle speed is a rough image-motion estimate. It is sensitive to perspective, camera movement, frame rate, tracking errors and calibration. It is not radar/LIDAR and must never be used alone to issue a legal penalty.
- Plate detection/OCR is experimental. For OCR text, install the Tesseract OCR application and `python -m pip install pytesseract`; ensure the Tesseract executable is on PATH. Plate characters must be checked by a human.
- **Vehicle Registry & Fines** supports demo owner records, manually confirmed violation entries, review/approve/reject states and optional SMTP email notifications. Use synthetic data for a portfolio demo.
- **Traffic Office** is intentionally prefilled with placeholders. An administrator must enter and verify the actual official office name, address, map link and payment instructions. No real payment processing is connected.
- Overspeeding is the only experimental camera-derived violation. Red-light, wrong-way, parking, helmet and seatbelt violations are manual evidence workflows; they are not represented as automatic AI detections.
- SMTP configuration is optional. Put credentials in a local `.env` file only; never commit secrets.

## Important limitations and responsible use
This is an educational/portfolio prototype, not a certified traffic monitoring or
road-safety system. It does not establish legal fault, generate an enforceable fine,
verify a vehicle owner against government records, or process payments. All violations
start as PENDING_REVIEW. Require authorized human review, secure evidence retention,
calibrated certified speed measurement, official government integrations and legal
compliance before any real-world use. Only analyze footage and personal data you are
authorized to process, and follow applicable privacy/CCTV laws.

## Licensing
The repository is provided under AGPL-3.0 terms (see LICENSE). Ultralytics and its
models have separate licensing terms; review the current terms before commercial
deployment or redistribution. Dependency licenses remain separate.
