from pathlib import Path
import sqlite3
from datetime import datetime, timezone

class EnforcementRepository:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS vehicle_owners (
                plate TEXT PRIMARY KEY, owner_name TEXT NOT NULL, phone TEXT DEFAULT '',
                email TEXT DEFAULT '', vehicle_type TEXT DEFAULT '')""")
            db.execute("""CREATE TABLE IF NOT EXISTS violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                plate TEXT NOT NULL, violation_type TEXT NOT NULL, measured_value REAL,
                speed_limit REAL, fine_amount REAL NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING_REVIEW',
                evidence_path TEXT DEFAULT '', owner_name TEXT DEFAULT '', contact TEXT DEFAULT '')""")
            db.execute("""CREATE TABLE IF NOT EXISTS office_settings (
                id INTEGER PRIMARY KEY CHECK(id=1), office_name TEXT, address TEXT,
                map_url TEXT, payment_instructions TEXT)""")
            db.execute("""INSERT OR IGNORE INTO office_settings VALUES
                (1,'Set traffic office name','Set verified office address','https://maps.google.com','Confirm payment methods with the official traffic authority.')""")

    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def save_owner(self, plate, owner_name, phone='', email='', vehicle_type=''):
        with self.connect() as db:
            db.execute("""INSERT INTO vehicle_owners VALUES (?,?,?,?,?)
                ON CONFLICT(plate) DO UPDATE SET owner_name=excluded.owner_name,
                phone=excluded.phone,email=excluded.email,vehicle_type=excluded.vehicle_type""",
                (plate.upper().strip(), owner_name.strip(), phone.strip(), email.strip(), vehicle_type.strip()))

    def owners(self):
        with self.connect() as db:
            return [dict(x) for x in db.execute('SELECT * FROM vehicle_owners ORDER BY plate')]

    def owner(self, plate):
        with self.connect() as db:
            row = db.execute('SELECT * FROM vehicle_owners WHERE plate=?', (plate.upper().strip(),)).fetchone()
            return dict(row) if row else None

    def create_violation(self, plate, violation_type, measured_value, speed_limit, fine_amount, evidence_path=''):
        owner = self.owner(plate) or {}
        with self.connect() as db:
            cur = db.execute("""INSERT INTO violations
                (created_at,plate,violation_type,measured_value,speed_limit,fine_amount,status,evidence_path,owner_name,contact)
                VALUES (?,?,?,?,?,?,'PENDING_REVIEW',?,?,?)""",
                (datetime.now(timezone.utc).isoformat(), plate.upper().strip(), violation_type,
                 measured_value, speed_limit, float(fine_amount), evidence_path,
                 owner.get('owner_name',''), owner.get('email') or owner.get('phone','')))
            return cur.lastrowid

    def violations(self, limit=500):
        with self.connect() as db:
            return [dict(x) for x in db.execute('SELECT * FROM violations ORDER BY id DESC LIMIT ?', (limit,))]

    def set_status(self, violation_id, status):
        if status not in {'PENDING_REVIEW','APPROVED','REJECTED','PAID'}:
            raise ValueError('Invalid violation status')
        with self.connect() as db:
            db.execute('UPDATE violations SET status=? WHERE id=?', (status, int(violation_id)))

    def office(self):
        with self.connect() as db:
            return dict(db.execute('SELECT * FROM office_settings WHERE id=1').fetchone())

    def save_office(self, name, address, map_url, instructions):
        with self.connect() as db:
            db.execute('UPDATE office_settings SET office_name=?,address=?,map_url=?,payment_instructions=? WHERE id=1',
                       (name,address,map_url,instructions))
