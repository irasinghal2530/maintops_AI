"""
The simulated plant database (SQLite).

Tools open it read-only, so nothing the LLM asks for can change it. The only writes are
the simulator building it, and (from Stage 3) a work order an engineer has approved.
"""

import sqlite3
from pathlib import Path

from maintops_ai.config import EQUIPMENT_DB

SCHEMA = """
CREATE TABLE equipment (
    motor_id            TEXT PRIMARY KEY,      -- e.g. M-104
    name                TEXT NOT NULL,         -- what it drives, e.g. 'Cooling water pump 2'
    location            TEXT NOT NULL,
    manufacturer        TEXT NOT NULL,
    model               TEXT NOT NULL,         -- type designation, e.g. M3BP 250SMA 4
    frame               TEXT NOT NULL,
    manual_source       TEXT NOT NULL,         -- key in config.MANUALS: which manual applies
    rated_power_kw      REAL NOT NULL,
    rated_voltage_v     REAL NOT NULL,
    rated_current_a     REAL NOT NULL,
    rated_speed_rpm     REAL NOT NULL,
    insulation_class    TEXT NOT NULL,
    installed_on        TEXT NOT NULL,         -- ISO date
    has_sensors         INTEGER NOT NULL,      -- 0: no condition monitoring fitted
    -- Alarm limits used by the trend analysis (simulated plant settings, not from the manuals)
    winding_temp_limit_c   REAL NOT NULL,
    bearing_temp_limit_c   REAL NOT NULL,
    vibration_limit_mm_s   REAL NOT NULL,
    current_limit_a        REAL NOT NULL
);

CREATE TABLE sensor_readings (
    motor_id        TEXT NOT NULL REFERENCES equipment(motor_id),
    ts              TEXT NOT NULL,             -- ISO timestamp, hourly
    load_pct        REAL,
    current_a       REAL,
    speed_rpm       REAL,
    winding_temp_c  REAL,
    bearing_temp_c  REAL,
    vibration_mm_s  REAL,                      -- RMS velocity at the drive-end bearing
    PRIMARY KEY (motor_id, ts)
);

CREATE TABLE incidents (
    incident_id       TEXT PRIMARY KEY,        -- e.g. INC-2024-031
    motor_id          TEXT NOT NULL,           -- may be a motor no longer in the registry
    manufacturer      TEXT NOT NULL,
    model             TEXT NOT NULL,
    occurred_on       TEXT NOT NULL,
    symptoms          TEXT NOT NULL,
    root_cause        TEXT NOT NULL,
    corrective_action TEXT NOT NULL,
    downtime_h        REAL NOT NULL
);

CREATE TABLE work_orders (
    work_order_id   TEXT PRIMARY KEY,
    motor_id        TEXT NOT NULL REFERENCES equipment(motor_id),
    title           TEXT NOT NULL,
    priority        TEXT NOT NULL,
    problem         TEXT NOT NULL,
    actions         TEXT NOT NULL,             -- JSON list
    evidence        TEXT NOT NULL,             -- JSON list
    status          TEXT NOT NULL,             -- approved / rejected
    approved_by     TEXT,
    created_at      TEXT NOT NULL
);

-- Ground truth of the simulation, for scoring anomaly detection only. No tool reads it.
CREATE TABLE sim_faults (
    motor_id    TEXT NOT NULL,
    fault       TEXT NOT NULL,                 -- cooling_restriction, overload, bearing_wear, sensor_offline
    starts_at   TEXT NOT NULL,
    description TEXT NOT NULL
);
"""

SIGNALS = ("load_pct", "current_a", "speed_rpm", "winding_temp_c", "bearing_temp_c", "vibration_mm_s")

# Signal -> equipment column holding its alarm limit (signals without one aren't checked)
LIMIT_COLUMNS = {
    "winding_temp_c": "winding_temp_limit_c",
    "bearing_temp_c": "bearing_temp_limit_c",
    "vibration_mm_s": "vibration_limit_mm_s",
    "current_a": "current_limit_a",
}


def connect_read_only(path: Path | None = None) -> sqlite3.Connection:
    """Open the database (default: EQUIPMENT_DB) so that any write fails: the tools only ever read."""
    path = path or EQUIPMENT_DB
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with: uv run maintops-ai simulate"
        )
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def create(path: Path) -> sqlite3.Connection:
    """Start an empty database at path (replacing any old one)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn
