from visionguard.core.detector import Detection
from visionguard.analytics.traffic import summarize, density_label, heatmap, crossing_direction

def test_summary():
    items = [Detection(2,"car",.9,0,0,10,10), Detection(0,"person",.8,1,1,5,8),
             Detection(5,"bus",.7,10,10,20,20)]
    result = summarize(items)
    assert result["total_objects"] == 3
    assert result["vehicle_count"] == 2
    assert result["person_count"] == 1

def test_density():
    assert density_label(1) == "Low"
    assert density_label(7) == "Moderate"
    assert density_label(12) == "High"

def test_heatmap():
    d = Detection(2,"car",.9,10,10,30,30)
    grid = heatmap([d],100,100,10)
    assert grid.shape == (10,10) and grid.sum() == 1

def test_crossing():
    assert crossing_direction((0,5),(0,20),10) == "down"
    assert crossing_direction((0,20),(0,5),10) == "up"
    assert crossing_direction((0,2),(0,5),10) is None
