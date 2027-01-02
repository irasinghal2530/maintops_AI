"""Equipment registry: which motor is this, what are its ratings and limits, which manual applies."""

from contextlib import closing

from maintops_ai.config import MANUALS
from maintops_ai.equipment.database import connect_read_only
from maintops_ai.tools.schemas import GetEquipment


def load_equipment(conn, motor_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM equipment WHERE motor_id = ?", (motor_id,)).fetchone()
    return dict(row) if row else None


def unknown_motor(conn, motor_id: str) -> dict:
    known = [r[0] for r in conn.execute("SELECT motor_id FROM equipment ORDER BY motor_id")]
    return {"error": f"No motor with ID {motor_id} in the equipment registry.", "known_motor_ids": known}


def get_equipment(args: GetEquipment) -> dict:
    with closing(connect_read_only()) as conn:
        eq = load_equipment(conn, args.motor_id)
        if eq is None:
            return unknown_motor(conn, args.motor_id)
    manual = MANUALS[eq["manual_source"]]
    return {
        "motor_id": eq["motor_id"], "name": eq["name"], "location": eq["location"],
        "manufacturer": eq["manufacturer"], "model": eq["model"], "frame": eq["frame"],
        "installed_on": eq["installed_on"], "has_sensors": bool(eq["has_sensors"]),
        "ratings": {k: eq[k] for k in ("rated_power_kw", "rated_voltage_v", "rated_current_a",
                                       "rated_speed_rpm", "insulation_class")},
        "alarm_limits": {k: eq[k] for k in ("winding_temp_limit_c", "bearing_temp_limit_c",
                                            "vibration_limit_mm_s", "current_limit_a")},
        "applicable_manual": {"id": eq["manual_source"],
                              "label": f"{manual['manufacturer']} {manual['document_code']} ({manual['revision']})"},
        "note": "Simulated plant record; alarm limits are plant settings, not manual values.",
    }
