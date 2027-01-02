"""
Deterministic sensor analysis: summaries, trends, limit violations and anomaly flags.
Plain numpy, no LLM, so the same readings always give the same numbers.

Two anomaly detectors, compared by `maintops-ai eval anomaly`:
  threshold  - an hour is flagged when any signal is above its alarm limit
  trend      - the 24-hour rolling median of a signal has drifted far above that motor's
               own normal level (its first 7 days), even while still under the limit
"""

import numpy as np

from maintops_ai.equipment.database import LIMIT_COLUMNS

# Trend detector: hours used as the motor's normal level, rolling window, and how many
# baseline standard deviations (of the rolling mean) count as drift
BASELINE_HOURS = 7 * 24
WINDOW_HOURS = 24
DRIFT_SIGMAS = 6.0
# Only these signals indicate trouble when they rise (speed dropping is a separate case)
TREND_SIGNALS = ("current_a", "winding_temp_c", "bearing_temp_c", "vibration_mm_s")


def rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    """
    Median of the last `window` values at each point (the first value repeated before the start).
    A median, not a mean: one-hour spikes such as a restart or a knock don't move it,
    while a fault that persists for half a day does.
    """
    padded = np.concatenate([np.full(window - 1, values[0]), values])
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)


def threshold_flags(readings: dict[str, np.ndarray], limits: dict[str, float]) -> np.ndarray:
    """True for each hour where any signal with a limit is above it."""
    n = len(next(iter(readings.values())))
    flags = np.zeros(n, dtype=bool)
    for signal, limit in limits.items():
        if signal in readings:
            flags |= readings[signal] > limit
    return flags


def trend_flags(readings: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Per signal, True where the rolling median is DRIFT_SIGMAS above its baseline level.
    The rolling median smooths away one-hour spikes and the daily load cycle, which the
    threshold detector reacts to. Needs a baseline: returns nothing for short histories.
    """
    flags = {}
    for signal in TREND_SIGNALS:
        values = readings.get(signal)
        if values is None or len(values) < BASELINE_HOURS + WINDOW_HOURS:
            continue
        smooth = rolling_median(values, WINDOW_HOURS)
        baseline = smooth[WINDOW_HOURS:BASELINE_HOURS]
        spread = max(baseline.std(), 1e-6)
        signal_flags = smooth > baseline.mean() + DRIFT_SIGMAS * spread
        signal_flags[:BASELINE_HOURS] = False
        flags[signal] = signal_flags
    return flags


def slope_per_day(values: np.ndarray) -> float:
    """Least-squares slope of hourly values, in units per day."""
    if len(values) < 2:
        return 0.0
    return float(np.polyfit(np.arange(len(values)), values, 1)[0] * 24)


def first_true(flags: np.ndarray, timestamps: list[str]) -> str | None:
    hits = np.flatnonzero(flags)
    return timestamps[hits[0]] if len(hits) else None


def summarize_signal(values: np.ndarray, timestamps: list[str], limit: float | None) -> dict:
    """Numbers an engineer would look at first, rounded so they can be quoted as given."""
    week = values[-7 * 24:]
    earlier = values[:-7 * 24]
    summary = {
        "mean": round(float(values.mean()), 1),
        "min": round(float(values.min()), 1),
        "max": round(float(values.max()), 1),
        "max_at": timestamps[int(values.argmax())],
        "latest": round(float(values[-1]), 1),
        "slope_per_day": round(slope_per_day(values), 2),
    }
    if len(earlier) >= 24:
        summary["mean_last_7d"] = round(float(week.mean()), 1)
        summary["mean_before_last_7d"] = round(float(earlier.mean()), 1)
    if limit is not None:
        above = values > limit
        summary.update(
            limit=limit,
            hours_above_limit=int(above.sum()),
            first_above_limit=first_true(above, timestamps),
        )
    return summary


def analyze(rows: list[dict], equipment: dict, signals: list[str], since: str) -> dict:
    """
    Summaries and limit violations for the readings from `since` on, plus trend-drift flags.
    Drift is computed on all rows given (the full history), because it needs the motor's
    first week as its baseline; a drift that began before `since` is still reported.
    """
    timestamps = [r["ts"] for r in rows]
    readings = {s: np.array([r[s] for r in rows], dtype=float) for s in signals}
    limits = {s: equipment[col] for s, col in LIMIT_COLUMNS.items() if s in signals}
    in_window = np.array([ts >= since for ts in timestamps])
    window_ts = [ts for ts, keep in zip(timestamps, in_window) if keep]

    drift = trend_flags(readings)
    summaries = {}
    for signal in signals:
        summaries[signal] = summarize_signal(readings[signal][in_window], window_ts, limits.get(signal))
        if signal in drift:
            summaries[signal]["drift_detected_from"] = first_true(drift[signal], timestamps)

    findings = []
    for signal, s in summaries.items():
        if s.get("hours_above_limit"):
            findings.append(
                f"{signal} above its limit of {s['limit']} for {s['hours_above_limit']} h, "
                f"first at {s['first_above_limit']}, max {s['max']}"
            )
        if s.get("drift_detected_from"):
            findings.append(f"{signal} drifting above its normal level since {s['drift_detected_from']}")
    return {
        "readings_analyzed": len(window_ts),
        "signals": summaries,
        "findings": findings or ["No limit violations or drift detected."],
    }
