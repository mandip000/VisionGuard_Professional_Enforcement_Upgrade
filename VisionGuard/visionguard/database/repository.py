import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

class Repository:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self):
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize(self):
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL, source_name TEXT NOT NULL,
                source_type TEXT NOT NULL, model_name TEXT NOT NULL,
                total_objects INTEGER NOT NULL, vehicle_count INTEGER NOT NULL,
                person_count INTEGER NOT NULL, density TEXT NOT NULL,
                class_counts TEXT NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_created ON sessions(created_at)")

    def save(self, source_name, source_type, model_name, summary, density):
        with self.connect() as db:
            cur = db.execute("""INSERT INTO sessions
                (created_at,source_name,source_type,model_name,total_objects,
                 vehicle_count,person_count,density,class_counts)
                VALUES (?,?,?,?,?,?,?,?,?)""",
                (datetime.now(timezone.utc).isoformat(), source_name, source_type,
                 model_name, int(summary["total_objects"]), int(summary["vehicle_count"]),
                 int(summary["person_count"]), density, json.dumps(summary["class_counts"])))
            return cur.lastrowid

    def list(self, limit=200):
        with self.connect() as db:
            rows = [dict(x) for x in db.execute(
                "SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (max(1, min(limit, 1000)),)
            ).fetchall()]
        for row in rows:
            row["class_counts"] = json.loads(row["class_counts"])
        return rows

    def delete(self, session_id):
        with self.connect() as db:
            cur = db.execute("DELETE FROM sessions WHERE id=?", (session_id,))
            return cur.rowcount > 0
