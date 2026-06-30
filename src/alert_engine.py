"""
SolarShield AI - Alert Engine & Automated Flare Database
============================================================
Persists every detected/forecasted flare event to a SQLite database and
generates dashboard-facing alerts when nowcast confidence or forecast
probability crosses operational thresholds.
"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import sqlite3

DB_PATH = Path(__file__).resolve().parent.parent / "db" / "flare_events.sqlite"
DB_PATH.parent.mkdir(exist_ok=True)

ALERT_NOWCAST_CONFIDENCE_THRESHOLD = 0.6   # confirm-as-flare confidence
ALERT_FORECAST_PROB_THRESHOLD = 0.5        # forecast probability to trigger a warning


SCHEMA = """
CREATE TABLE IF NOT EXISTS flare_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    detector TEXT,
    peak_flux REAL,
    flare_class TEXT,
    duration_s REAL,
    forecast_probability_15min REAL,
    forecast_probability_30min REAL,
    forecast_probability_60min REAL,
    detected_by TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    alert_type TEXT NOT NULL,        -- 'NOWCAST' or 'FORECAST'
    message TEXT NOT NULL,
    severity TEXT,                   -- flare class or horizon label
    value REAL,                      -- confidence or probability
    created_at TEXT NOT NULL
);
"""


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db():
    conn = get_connection()
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


def log_flare_event(timestamp, detector, peak_flux, flare_class, duration_s,
                     forecast_probs: dict | None = None, detected_by: str = "XGBoost+RuleEngine"):
    forecast_probs = forecast_probs or {}
    conn = get_connection()
    conn.execute(
        """INSERT INTO flare_events
           (timestamp, detector, peak_flux, flare_class, duration_s,
            forecast_probability_15min, forecast_probability_30min, forecast_probability_60min,
            detected_by, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            str(timestamp), detector, float(peak_flux), flare_class, float(duration_s),
            forecast_probs.get("15min"), forecast_probs.get("30min"), forecast_probs.get("60min"),
            detected_by, datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def log_alert(timestamp, alert_type: str, message: str, severity: str, value: float):
    conn = get_connection()
    conn.execute(
        """INSERT INTO alerts (timestamp, alert_type, message, severity, value, created_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (str(timestamp), alert_type, message, severity, float(value), datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    conn.close()


def evaluate_alerts(timestamp, nowcast_result: dict, forecast_result: dict) -> list[dict]:
    """
    Given the latest nowcast + forecast model outputs, decide which alerts
    (if any) should fire, log them, and return them for display.
    """
    fired = []

    flare_class = nowcast_result.get("flare_class")
    confidence = nowcast_result.get("confidence", 0.0)
    if flare_class and flare_class != "NoFlare" and confidence >= ALERT_NOWCAST_CONFIDENCE_THRESHOLD:
        msg = f"\u26a0 {flare_class}-class flare detected (confidence {confidence:.0%})"
        log_alert(timestamp, "NOWCAST", msg, flare_class, confidence)
        fired.append({"type": "NOWCAST", "message": msg, "severity": flare_class, "value": confidence})

    for horizon, prob in (forecast_result or {}).items():
        if prob >= ALERT_FORECAST_PROB_THRESHOLD:
            msg = f"\u26a0 Solar flare expected within {horizon} (probability {prob:.0%})"
            log_alert(timestamp, "FORECAST", msg, horizon, prob)
            fired.append({"type": "FORECAST", "message": msg, "severity": horizon, "value": prob})

    return fired


def get_recent_flares(limit: int = 50):
    conn = get_connection()
    cur = conn.execute(
        "SELECT * FROM flare_events ORDER BY timestamp DESC LIMIT ?", (limit,)
    )
    cols = [c[0] for c in cur.description]
    rows = [dict(zip(cols, row)) for row in cur.fetchall()]
    conn.close()
    return rows


def get_recent_alerts(limit: int = 50):
    conn = get_connection()
    cur = conn.execute(
        "SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?", (limit,)
    )
    cols = [c[0] for c in cur.description]
    rows = [dict(zip(cols, row)) for row in cur.fetchall()]
    conn.close()
    return rows


if __name__ == "__main__":
    init_db()
    print(f"Initialized database at {DB_PATH}")

    # smoke test
    log_flare_event("2026-06-18T12:00:00Z", "SDD2", peak_flux=42.0, flare_class="B",
                     duration_s=120, forecast_probs={"15min": 0.3, "30min": 0.5, "60min": 0.7})
    alerts = evaluate_alerts(
        "2026-06-18T12:00:00Z",
        nowcast_result={"flare_class": "B", "confidence": 0.75},
        forecast_result={"15min": 0.3, "30min": 0.55, "60min": 0.72},
    )
    print(f"Alerts fired: {len(alerts)}")
    for a in alerts:
        print(" -", a["message"])

    print("\nRecent flare events:")
    for row in get_recent_flares(5):
        print(" ", row)
