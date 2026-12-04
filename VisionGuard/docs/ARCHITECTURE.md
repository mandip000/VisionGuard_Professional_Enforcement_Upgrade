# Architecture

The Streamlit dashboard calls the reusable `ObjectDetector` wrapper. Image inference
uses YOLO prediction; video inference uses YOLO tracking with ByteTrack persistence.
OpenCV reads/writes video frames. Analytics derives class counts, density heuristics
and heatmaps. SQLite stores analysis summaries. FastAPI exposes a health route and
an image-detection endpoint.

For production multi-user deployment, separate inference into a worker service,
add authentication, rate limiting, queue-based video jobs, observability, secure
object storage and PostgreSQL migrations.
