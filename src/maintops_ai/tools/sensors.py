"""Sensor tools: history and trend analysis, with explicit errors when data is missing."""

from contextlib import closing
from datetime import datetime, timedelta

from maintops_ai.config import SIM_NOW
from maintops_ai.equipment.database import SIGNALS, connect_read_only
from maintops_ai.tools.analytics import analyze
from maintops_ai.tools.registry import load_equipment, unknown_motor
from maintops_ai.tools.schemas import AnalyzeSensorTrends, GetSensorHistory

HOURLY_MAX_DAYS = 3  # hourly history is capped at 72 points; longer windows come as daily means


def since(days: int) -> str:
    return (datetime.fromisoformat(SIM_NOW) - timedelta(days=days)).isoformat()


def no_readings(conn, equipment: dict, days: int) -> dict | None:
    """An explicit error when there's nothing to read, saying why; None when there is data."""
    if not equipment["has_sensors"]:
        return {"error": f"{equipment['motor_id']} has no condition-monitoring sensors fitted; no readings exist."}
    latest = conn.execute("SELECT MAX(ts) FROM sensor_readings WHERE motor_id = ?", (equipment["motor_id"],)).fetchone()[0]
    if latest is None:
        return {"error": f"No readings stored for {equipment['motor_id']}."}
    if latest < since(days):
        # Give the last real reading too: with nothing to quote, a model is tempted to invent one
        last = conn.execute("SELECT * FROM sensor_readings WHERE motor_id = ? AND ts = ?",
                            (equipment["motor_id"], latest)).fetchone()
        return {
            "error": f"No readings for {equipment['motor_id']} in the last {days} days: data stops at {latest}. "
                     "The sensors or their gateway may be offline.",
            "latest_reading": latest,
            "last_known_values": {k: last[k] for k in SIGNALS},
        }
    return None


def readings(conn, motor_id: str, columns: list[str], start: str | None = None) -> list[dict]:
    cols = ", ".join(["ts", *columns])  # column names come from the Signal Literal, never from free text
    sql = f"SELECT {cols} FROM sensor_readings WHERE motor_id = ?"
    params = [motor_id]
    if start:
        sql += " AND ts >= ?"
        params.append(start)
    return [dict(r) for r in conn.execute(sql + " ORDER BY ts", params)]


def data_gap(rows: list[dict], start: str) -> str | None:
    """Notes missing hours in the window, so partial data isn't mistaken for complete."""
    expected = int((datetime.fromisoformat(SIM_NOW) - datetime.fromisoformat(start)).total_seconds() // 3600)
    if len(rows) < expected:
        return f"Only {len(rows)} of {expected} hourly readings exist in this window; the latest is {rows[-1]['ts']}."
    return None


def get_sensor_history(args: GetSensorHistory) -> dict:
    with closing(connect_read_only()) as conn:
        eq = load_equipment(conn, args.motor_id)
        if eq is None:
            return unknown_motor(conn, args.motor_id)
        if error := no_readings(conn, eq, args.days):
            return error
        start = since(args.days)
        rows = readings(conn, args.motor_id, list(args.signals), start)

    result = {"motor_id": args.motor_id, "from": start, "to": rows[-1]["ts"]}
    if args.days <= HOURLY_MAX_DAYS:
        result.update(resolution="hourly", readings=rows)
    else:
        days = {}
        for r in rows:
            days.setdefault(r["ts"][:10], []).append(r)
        result.update(resolution="daily mean and max of hourly readings", readings=[
            {"date": d, **{s: {"mean": round(sum(r[s] for r in day) / len(day), 1),
                               "max": round(max(r[s] for r in day), 1)} for s in args.signals}}
            for d, day in days.items()
        ])
    if gap := data_gap(rows, start):
        result["warning"] = gap
    return result


def analyze_sensor_trends(args: AnalyzeSensorTrends) -> dict:
    with closing(connect_read_only()) as conn:
        eq = load_equipment(conn, args.motor_id)
        if eq is None:
            return unknown_motor(conn, args.motor_id)
        if error := no_readings(conn, eq, args.days):
            return error
        start = since(args.days)
        history = readings(conn, args.motor_id, list(args.signals))  # full history: drift needs the baseline

    result = {"motor_id": args.motor_id, "window": f"{start} to {SIM_NOW}",
              **analyze(history, eq, list(args.signals), start)}
    if gap := data_gap([r for r in history if r["ts"] >= start], start):
        result["warning"] = gap
    result["note"] = ("Deterministic statistics on simulated data. Limit violations and drift are anomaly "
                      "evidence, not a diagnosis.")
    return result
