import sqlite3
from datetime import datetime

import config


SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path TEXT,
    true_label TEXT,
    predicted_label TEXT,
    raw_probability REAL,
    calibrated_probability REAL,
    confidence REAL,
    decision TEXT,
    created_at TEXT
);
"""


def init_db(db_path=f"../{config.DB_PATH}"):
    conn = sqlite3.connect(db_path)
    conn.execute(SCHEMA)
    conn.commit()
    conn.close()


def log_prediction(image_path, true_label, predicted_label, raw_prob,
                    cal_prob, confidence, decision, db_path=f"../{config.DB_PATH}"):
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO predictions "
        "(image_path, true_label, predicted_label, raw_probability, calibrated_probability, "
        "confidence, decision, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (image_path, true_label, predicted_label, raw_prob, cal_prob,
         confidence, decision, datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()


def query_abstained_cases(db_path=f"../{config.DB_PATH}"):
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT image_path, true_label, calibrated_probability, confidence "
        "FROM predictions WHERE decision = 'abstain'"
    ).fetchall()
    conn.close()
    return rows


def summary_stats(db_path=f"../{config.DB_PATH}"):
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT COUNT(*), "
        "SUM(CASE WHEN decision='predict' THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN decision='predict' AND true_label != predicted_label THEN 1 ELSE 0 END) "
        "FROM predictions"
    ).fetchone()
    conn.close()
    total, predicted, wrong = row
    return {
        "total": total,
        "predicted": predicted,
        "abstained": total - predicted if total else 0,
        "selective_risk": (wrong / predicted) if predicted else None,
    }
