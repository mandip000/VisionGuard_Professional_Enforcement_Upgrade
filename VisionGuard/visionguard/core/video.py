from pathlib import Path
import cv2
from visionguard.analytics.traffic import summarize, density_label
from visionguard.core.config import MAX_VIDEO_FRAMES

def analyze_video(path, detector, confidence=0.35, iou=0.45,
                  max_frames=MAX_VIDEO_FRAMES, progress=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open this video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    output = Path(path).with_name(Path(path).stem + "_visionguard.mp4")
    writer = None
    summaries = []
    processed = 0
    try:
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height))
        if not writer.isOpened():
            raise ValueError("Could not initialize output video writer.")
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, detections = detector.track(frame, confidence, iou)
            writer.write(annotated)
            summaries.append(summarize(detections))
            processed += 1
            if progress and total > 0:
                progress(min(processed / min(total, max_frames), 1.0))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if processed == 0:
        output.unlink(missing_ok=True)
        raise ValueError("No readable frames found in this video.")
    avg = sum(x["total_objects"] for x in summaries) / processed
    summary = {
        "processed_frames": processed, "source_frames": total,
        "fps": round(fps, 2), "width": width, "height": height,
        "peak_objects": max(x["total_objects"] for x in summaries),
        "average_objects_per_frame": round(avg, 2),
        "vehicle_count_peak": max(x["vehicle_count"] for x in summaries),
        "person_count_peak": max(x["person_count"] for x in summaries),
        "class_counts_peak": {k: max(x["class_counts"].get(k, 0) for x in summaries)
                              for k in set().union(*(x["class_counts"] for x in summaries))},
        "density": density_label(round(avg)),
        "duration_seconds": round(processed / fps, 2)
    }
    return output, summary
