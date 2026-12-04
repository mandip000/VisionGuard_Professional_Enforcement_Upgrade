from collections import Counter
import numpy as np
from visionguard.core.detector import Detection

VEHICLES = {"car", "motorcycle", "bus", "truck"}

def summarize(detections):
    counts = Counter(d.label for d in detections)
    return {
        "total_objects": sum(counts.values()),
        "vehicle_count": sum(counts[x] for x in VEHICLES),
        "person_count": counts["person"],
        "class_counts": dict(counts),
    }

def density_label(count):
    # Object-count heuristic only; not a calibrated traffic-engineering measure.
    if count <= 3:
        return "Low"
    if count <= 10:
        return "Moderate"
    return "High"

def heatmap(detections, width, height, grid_size=64):
    if min(width, height, grid_size) <= 0:
        raise ValueError("Dimensions and grid size must be positive.")
    grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    for d in detections:
        cx, cy = (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2
        x = min(grid_size - 1, max(0, int(cx / width * grid_size)))
        y = min(grid_size - 1, max(0, int(cy / height * grid_size)))
        grid[y, x] += 1
    return grid

def crossing_direction(previous, current, line_y):
    py, cy = previous[1], current[1]
    if py < line_y <= cy:
        return "down"
    if py >= line_y > cy:
        return "up"
    return None
