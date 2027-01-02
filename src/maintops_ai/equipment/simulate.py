"""
Build the simulated plant database: 8 motors, 30 days of hourly sensor readings,
past incidents, and an empty work-order table.

EVERYTHING HERE IS SYNTHETIC. The motor models are real ABB and Baldor type designations,
so the right manual applies to each, but the ratings are approximate, the alarm limits are
invented plant settings, and the readings, faults and incidents are made up. The random
seed is fixed, so every build gives the same data and the evaluation answers stay valid.

Scenarios (the ground truth is stored in sim_faults, which no tool reads):
  M-101, M-103, M-108  healthy, with a few harmless one-hour spikes (restarts, a knock)
  M-102  overload: the driven load creeps up from day 18, current goes above rated
  M-104  cooling restriction: from day 16 the winding heats more for the same load
  M-105  bearing wear: from day 12 vibration and bearing temperature rise
  M-106  sensors offline: no readings after day 22
  M-107  no condition monitoring fitted: no readings at all

Usage: uv run maintops-ai simulate
"""

from datetime import datetime, timedelta

import numpy as np

from maintops_ai.config import EQUIPMENT_DB, SIM_DAYS, SIM_NOW
from maintops_ai.equipment.database import create

SEED = 42
HOURS = SIM_DAYS * 24
START = datetime.fromisoformat(SIM_NOW) - timedelta(hours=HOURS)

# motor_id, name, location, manufacturer, model, frame, manual, kW, V, A, rpm, insulation,
# installed, has_sensors, limits (winding °C, bearing °C, vibration mm/s, current A)
MOTORS = [
    ("M-101", "Cooling water pump 1", "Pump house A", "ABB", "M3BP 160MLA 4", "160", "maint_data",
     11, 400, 20.5, 1475, "F", "2019-04-12", 1, (130, 90, 4.5, 20.5)),
    ("M-102", "Conveyor drive C3", "Packing hall", "ABB", "M3BP 200MLA 4", "200", "maint_data",
     30, 400, 54.0, 1482, "F", "2020-09-03", 1, (130, 90, 4.5, 54.0)),
    ("M-103", "Exhaust fan 2", "Paint shop", "ABB", "M3AA 132SMB 4", "132", "maint_data",
     7.5, 400, 14.6, 1450, "F", "2021-01-20", 1, (130, 90, 4.5, 14.6)),
    ("M-104", "Cooling water pump 2", "Pump house A", "ABB", "M3BP 250SMA 4", "250", "maint_data",
     55, 400, 98.0, 1487, "F", "2018-06-30", 1, (130, 90, 4.5, 98.0)),
    ("M-105", "Top drive motor A", "Drilling rig 1", "Baldor-Reliance", "RPM AC P40L6512", "L4046",
     "baldor_mn431", 750, 600, 850.0, 1200, "H", "2022-03-15", 1, (155, 95, 4.5, 850.0)),
    ("M-106", "Top drive motor B", "Drilling rig 1", "Baldor-Reliance", "RPM AC P40L7710", "L4070",
     "baldor_mn431", 1150, 600, 1300.0, 1200, "H", "2022-03-15", 1, (155, 95, 4.5, 1300.0)),
    ("M-107", "Mixer agitator", "Batch plant", "ABB", "M3BP 160MLB 4", "160", "maint_data",
     15, 400, 27.5, 1476, "F", "2026-11-28", 0, (130, 90, 4.5, 27.5)),
    ("M-108", "Mud pump motor", "Drilling rig 2", "Baldor-Reliance", "RPM AC P40L6514", "L4046",
     "baldor_mn431", 750, 600, 850.0, 1200, "H", "2023-08-01", 1, (155, 95, 4.5, 850.0)),
]

FAULTS = [
    ("M-102", "overload", 17 * 24, "Driven load creeps up to about 115% of rating; current exceeds rated."),
    ("M-104", "cooling_restriction", 15 * 24,
     "Winding heats more for the same load (blocked air intake); current stays normal."),
    ("M-105", "bearing_wear", 11 * 24, "Drive-end bearing wear: vibration and bearing temperature rise."),
    ("M-106", "sensor_offline", 22 * 24, "Condition-monitoring gateway offline: no readings after this time."),
]

# Past incidents (synthetic). Some are on motors no longer in the registry.
INCIDENTS = [
    ("INC-2023-004", "M-104", "ABB", "M3BP 250SMA 4", "2023-07-18",
     "Winding temperature high alarm in summer; motor tripped on thermal protection; current normal",
     "Fan cover air intake blocked by debris and leaves", "Cleaned fan cover and intake grille; added monthly cleaning to route", 6),
    ("INC-2023-011", "M-099", "ABB", "M3BP 250SMA 4", "2023-10-02",
     "Overheating and high current; motor slow to reach speed",
     "Pump impeller fouled, pump drawing excess load", "Cleaned impeller; checked pump curve against motor rating", 14),
    ("INC-2024-002", "M-102", "ABB", "M3BP 200MLA 4", "2024-02-09",
     "Overload relay trips during peak shift; high current; conveyor jams",
     "Conveyor belt overloaded and misaligned rollers increasing drag", "Realigned rollers; limited feed rate; reset overload", 4),
    ("INC-2024-017", "M-105", "Baldor-Reliance", "RPM AC P40L6512", "2024-05-21",
     "Rising vibration at drive-end bearing; bearing temperature rising; noise",
     "Drive-end bearing lubrication interval missed, bearing worn", "Replaced drive-end bearing; regreased; corrected lubrication schedule", 30),
    ("INC-2024-023", "M-108", "Baldor-Reliance", "RPM AC P40L6514", "2024-08-30",
     "High winding RTD reading 190 C while motor surface cool",
     "Loose RTD lead in auxiliary terminal box", "Secured RTD leads; confirmed readings", 2),
    ("INC-2024-031", "M-101", "ABB", "M3BP 160MLA 4", "2024-11-12",
     "Vibration increase after pump maintenance; noise at coupling",
     "Coupling misalignment after pump reinstallation", "Realigned motor and pump coupling", 3),
    ("INC-2025-003", "M-090", "Baldor-Reliance", "RPM AC P40L7710", "2025-01-27",
     "Motor overheating; blower filter alarm; winding temperature high",
     "Blower inlet filter clogged, insufficient cooling air", "Replaced blower filters; checked cooling air volume", 8),
    ("INC-2025-009", "M-103", "ABB", "M3AA 132SMB 4", "2025-04-04",
     "Hot bearings and noise",
     "Excess grease in bearing", "Removed excess grease; bearing not more than half full", 2),
    ("INC-2025-014", "M-106", "Baldor-Reliance", "RPM AC P40L7710", "2025-06-15",
     "Excessive vibration at start-up after rig move",
     "Foundation bolts loose, structural resonance", "Retightened foundation bolts; checked foot planarity", 12),
    ("INC-2025-020", "M-102", "ABB", "M3BP 200MLA 4", "2025-09-10",
     "Motor fails to start; overload trips",
     "Low supply voltage during start", "Corrected supply cable connection; checked voltage", 5),
    ("INC-2025-026", "M-108", "Baldor-Reliance", "RPM AC P40L6514", "2025-12-03",
     "Vibration rising over two weeks; bearing temperature rising; grease discoloured",
     "Bearing contaminated with drilling mud", "Replaced bearings and seals; cleaned housing", 36),
    ("INC-2026-005", "M-104", "ABB", "M3BP 250SMA 4", "2026-03-22",
     "Winding temperature drifting up over several days at normal load",
     "Cooling fins coated with dust and oil mist", "Cleaned motor frame and fins", 4),
    ("INC-2026-012", "M-106", "Baldor-Reliance", "RPM AC P40L7710", "2026-07-19",
     "No sensor data in dashboard for three days",
     "Condition-monitoring gateway lost power", "Restored gateway power supply; added offline alarm", 0),
    ("INC-2026-018", "M-101", "ABB", "M3BP 160MLA 4", "2026-09-08",
     "Overheating at low speed on converter supply",
     "Motor run below base speed for long periods with insufficient self-cooling", "Raised minimum speed setting", 1),
]


def daily_cycle(hours: np.ndarray, phase: float = 0.0) -> np.ndarray:
    return np.sin(2 * np.pi * (hours % 24) / 24 + phase)


def simulate_motor(rng: np.random.Generator, motor: tuple, fault: tuple | None) -> np.ndarray:
    """Hourly readings for one motor: rows of (load, current, speed, winding, bearing, vibration)."""
    (_, _, _, _, _, _, _, _, _, rated_a, rated_rpm, insulation, _, _, _) = motor
    h = np.arange(HOURS)
    fault_name, fault_start = (fault[1], fault[2]) if fault else (None, HOURS)
    progress = np.clip((h - fault_start) / max(HOURS - fault_start, 1), 0, 1)  # 0 -> 1 over the fault

    load = 72 + 12 * daily_cycle(h, rng.uniform(0, 2 * np.pi)) + rng.normal(0, 3, HOURS)
    if fault_name == "overload":
        load = load + 38 * progress
    load = np.clip(load, 30, 125)

    ambient = 24 + 5 * daily_cycle(h, -np.pi / 2) + rng.normal(0, 0.5, HOURS)
    current = rated_a * (0.32 + 0.68 * load / 100) * (1 + rng.normal(0, 0.01, HOURS))
    speed = rated_rpm * (1 - 0.012 * load / 100) + rng.normal(0, 0.4, HOURS)

    # Winding rise grows with load squared; class H motors are designed to run hotter
    rated_rise = 70 if insulation == "H" else 55
    cooling = 1 + 1.5 * progress if fault_name == "cooling_restriction" else 1
    winding = ambient + rated_rise * (load / 100) ** 2 * cooling + rng.normal(0, 1.0, HOURS)

    bearing = ambient + 18 + 8 * load / 100 + rng.normal(0, 0.6, HOURS)
    vibration = 1.6 + 0.2 * load / 100 + rng.normal(0, 0.12, HOURS)
    if fault_name == "bearing_wear":
        vibration = vibration + 5.5 * progress**2
        bearing = bearing + 24 * progress**2

    readings = np.column_stack([load, current, speed, winding, bearing, vibration])

    if fault_name is None:
        # Harmless one-hour spikes: a restart (current), a knock (vibration). Not faults.
        for hour in rng.choice(HOURS, size=3, replace=False):
            readings[hour, 1] *= 1.25
            readings[hour, 5] += 3.2
    if fault_name == "sensor_offline":
        readings[fault_start:] = np.nan
    return readings


def build() -> None:
    rng = np.random.default_rng(SEED)
    conn = create(EQUIPMENT_DB)
    faults = {f[0]: f for f in FAULTS}

    for motor in MOTORS:
        *columns, limits = motor
        conn.execute("INSERT INTO equipment VALUES (" + ",".join("?" * 18) + ")", (*columns, *limits))
        readings = simulate_motor(rng, motor, faults.get(motor[0]))  # always draw, so seeds stay aligned
        if not motor[13]:
            continue
        rows = [
            (motor[0], (START + timedelta(hours=int(i))).isoformat(), *map(lambda v: round(float(v), 2), row))
            for i, row in enumerate(readings)
            if not np.isnan(row).any()
        ]
        conn.executemany("INSERT INTO sensor_readings VALUES (?,?,?,?,?,?,?,?)", rows)

    for motor_id, fault, start_hour, description in FAULTS:
        starts_at = (START + timedelta(hours=start_hour)).isoformat()
        conn.execute("INSERT INTO sim_faults VALUES (?,?,?,?)", (motor_id, fault, starts_at, description))

    conn.executemany("INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?,?)", INCIDENTS)
    conn.commit()

    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("equipment", "sensor_readings", "incidents", "sim_faults")}
    conn.close()
    print(f"Built {EQUIPMENT_DB} (synthetic data): {counts}")
