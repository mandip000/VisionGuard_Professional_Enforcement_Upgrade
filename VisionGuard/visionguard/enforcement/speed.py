from dataclasses import dataclass
from time import monotonic

@dataclass
class SpeedReading:
    track_id: int
    speed_kmh: float
    distance_m: float
    elapsed_s: float

class SpeedEstimator:
    """Approximate speed from image-plane motion after manual scene calibration.

    pixels_per_meter is the number of image pixels representing one metre at the
    monitored road plane. This is NOT a certified radar/LIDAR measurement.
    """
    def __init__(self, pixels_per_meter: float, max_gap_s: float = 2.0):
        if pixels_per_meter <= 0:
            raise ValueError("pixels_per_meter must be greater than zero")
        self.pixels_per_meter = float(pixels_per_meter)
        self.max_gap_s = float(max_gap_s)
        self.previous = {}

    def update(self, track_id: int, center_xy, timestamp=None):
        now = monotonic() if timestamp is None else float(timestamp)
        center = (float(center_xy[0]), float(center_xy[1]))
        old = self.previous.get(int(track_id))
        self.previous[int(track_id)] = (center, now)
        if old is None:
            return None
        old_center, old_time = old
        elapsed = now - old_time
        if elapsed <= 0 or elapsed > self.max_gap_s:
            return None
        dx, dy = center[0] - old_center[0], center[1] - old_center[1]
        distance_m = ((dx * dx + dy * dy) ** 0.5) / self.pixels_per_meter
        return SpeedReading(int(track_id), distance_m / elapsed * 3.6, distance_m, elapsed)

    def retain(self, active_ids):
        active = {int(x) for x in active_ids if x is not None}
        self.previous = {k: v for k, v in self.previous.items() if k in active}
