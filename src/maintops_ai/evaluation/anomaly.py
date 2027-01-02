"""
Compare three anomaly detectors on the simulated motors, against the simulation's ground truth.

  threshold         any signal above its alarm limit
  trend             24-hour rolling median drifted far above the motor's own first week
  isolation_forest  scikit-learn IsolationForest fitted on each motor's first week

Scored per motor (was a fault flagged, and how many hours after it began? did a healthy
motor raise a false alarm?) and per hour (precision and recall of the flagged hours).
The sensor-offline fault is left out: it has no readings to flag; the tools report it as
missing data instead.

The data is synthetic and small (3 faults, 3 healthy motors): this shows how the methods
behave on these scenarios, not how they would do on a real plant.

Usage: uv run maintops-ai eval anomaly
"""

import json
from datetime import datetime

import numpy as np
from sklearn.ensemble import IsolationForest

from maintops_ai.config import RESULTS_DIR
from maintops_ai.equipment.database import LIMIT_COLUMNS, connect_read_only
from maintops_ai.tools.analytics import BASELINE_HOURS, WINDOW_HOURS, rolling_median, threshold_flags, trend_flags

FEATURES = ("load_pct", "current_a", "winding_temp_c", "bearing_temp_c", "vibration_mm_s")
DETECTED_FAULTS = ("overload", "cooling_restriction", "bearing_wear")


def isolation_forest_flags(readings: dict[str, np.ndarray]) -> np.ndarray:
    """
    Fit on the first week (assumed normal) and flag later hours scored as outliers.
    Features are 24-hour rolling medians, like the trend detector, so the two differ only in
    the method: one signal at a time with a fixed rule, or all signals together, learned.
    """
    X = np.column_stack([rolling_median(readings[f], WINDOW_HOURS) for f in FEATURES])
    model = IsolationForest(n_estimators=200, contamination=0.01, random_state=0)
    model.fit(X[WINDOW_HOURS:BASELINE_HOURS])
    flags = model.predict(X) == -1
    flags[:BASELINE_HOURS] = False
    return flags


def score(results: list[dict]) -> dict:
    faulty = [r for r in results if r["fault"]]
    healthy = [r for r in results if not r["fault"]]
    tp = sum(r["true_positive_hours"] for r in results)
    fp = sum(r["false_positive_hours"] for r in results)
    fault_hours = sum(r["fault_hours"] for r in results)
    delays = [r["delay_h"] for r in faulty if r["delay_h"] is not None]
    return {
        "faults_detected": f"{len(delays)}/{len(faulty)}",
        "mean_delay_h": round(float(np.mean(delays)), 1) if delays else None,
        "healthy_motors_with_false_alarms": f"{sum(r['false_positive_hours'] > 0 for r in healthy)}/{len(healthy)}",
        "hour_precision": round(tp / (tp + fp), 2) if tp + fp else None,
        "hour_recall": round(tp / fault_hours, 2) if fault_hours else None,
    }


def evaluate() -> dict:
    conn = connect_read_only()
    faults = {r["motor_id"]: dict(r) for r in conn.execute("SELECT * FROM sim_faults")}
    detectors = {"threshold": [], "trend": [], "isolation_forest": []}

    for eq in conn.execute("SELECT * FROM equipment WHERE has_sensors = 1"):
        fault = faults.get(eq["motor_id"])
        if fault and fault["fault"] not in DETECTED_FAULTS:
            continue
        rows = conn.execute("SELECT * FROM sensor_readings WHERE motor_id = ? ORDER BY ts", (eq["motor_id"],)).fetchall()
        ts = [r["ts"] for r in rows]
        readings = {f: np.array([r[f] for r in rows], dtype=float) for f in FEATURES}
        limits = {s: eq[col] for s, col in LIMIT_COLUMNS.items()}
        truth = np.array([fault is not None and t >= fault["starts_at"] for t in ts])

        drift = trend_flags(readings)
        flags = {
            "threshold": threshold_flags(readings, limits),
            "trend": np.any(np.column_stack(list(drift.values())), axis=1),
            "isolation_forest": isolation_forest_flags(readings),
        }
        for name, f in flags.items():
            # Only score after the baseline week, which the learned detectors can't flag
            f, t, times = f[BASELINE_HOURS:], truth[BASELINE_HOURS:], ts[BASELINE_HOURS:]
            hits = np.flatnonzero(f & t)
            delay = None
            if fault and len(hits):
                start = datetime.fromisoformat(fault["starts_at"])
                delay = (datetime.fromisoformat(times[hits[0]]) - start).total_seconds() / 3600
            detectors[name].append({
                "motor_id": eq["motor_id"],
                "fault": fault["fault"] if fault else None,
                "fault_hours": int(t.sum()),
                "true_positive_hours": int((f & t).sum()),
                "false_positive_hours": int((f & ~t).sum()),
                "first_flag": times[np.flatnonzero(f)[0]] if f.any() else None,
                "delay_h": delay,
            })
    conn.close()

    return {
        "data": "synthetic (maintops_ai.equipment.simulate)",
        "summary": {name: score(results) for name, results in detectors.items()},
        "per_motor": detectors,
    }


def run() -> None:
    """Evaluate, print the comparison and save the report."""
    report = evaluate()
    print(f"{'detector':<18}{'faults found':<14}{'mean delay h':<14}{'false alarms':<14}{'precision':<11}recall")
    for name, s in report["summary"].items():
        print(f"{name:<18}{s['faults_detected']:<14}{str(s['mean_delay_h']):<14}"
              f"{s['healthy_motors_with_false_alarms']:<14}{str(s['hour_precision']):<11}{s['hour_recall']}")
    print("\nPer fault (delay in hours after the fault began):")
    for i, r in enumerate(report["per_motor"]["threshold"]):
        if r["fault"]:
            delays = {n: report["per_motor"][n][i]["delay_h"] for n in report["per_motor"]}
            print(f"  {r['motor_id']} {r['fault']:<22} " + "  ".join(f"{n}={d}" for n, d in delays.items()))

    out = RESULTS_DIR / f"anomaly_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")
