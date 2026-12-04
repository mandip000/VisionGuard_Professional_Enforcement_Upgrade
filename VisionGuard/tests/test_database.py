from visionguard.database.repository import Repository

def test_repository_roundtrip(tmp_path):
    repo = Repository(tmp_path / "test.sqlite")
    summary = {"total_objects":3,"vehicle_count":2,"person_count":1,
               "class_counts":{"car":2,"person":1}}
    sid = repo.save("street.jpg","image","yolo11n.pt",summary,"Low")
    rows = repo.list()
    assert rows[0]["id"] == sid
    assert rows[0]["class_counts"]["car"] == 2
    assert repo.delete(sid)
    assert repo.list() == []
