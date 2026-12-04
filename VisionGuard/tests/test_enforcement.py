from visionguard.enforcement.speed import SpeedEstimator
from visionguard.enforcement.service import EnforcementRepository

def test_speed_estimator_uses_calibration():
    estimator = SpeedEstimator(pixels_per_meter=10)
    assert estimator.update(1, (0, 0), timestamp=1.0) is None
    reading = estimator.update(1, (100, 0), timestamp=2.0)
    assert reading is not None
    assert round(reading.speed_kmh, 1) == 36.0

def test_violation_starts_pending_review(tmp_path):
    repo = EnforcementRepository(tmp_path / "test.db")
    repo.save_owner("BA 2 PA 1234", "Demo Owner", email="demo@example.com")
    item_id = repo.create_violation("BA 2 PA 1234", "Overspeeding", 65, 50, 1500)
    item = repo.violations()[0]
    assert item["id"] == item_id
    assert item["status"] == "PENDING_REVIEW"
    assert item["owner_name"] == "Demo Owner"
    repo.set_status(item_id, "APPROVED")
    assert repo.violations()[0]["status"] == "APPROVED"
