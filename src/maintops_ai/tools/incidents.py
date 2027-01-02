"""Maintenance history: past incidents ranked by similarity to the current symptoms."""

import re
from contextlib import closing

from maintops_ai.equipment.database import connect_read_only
from maintops_ai.tools.registry import load_equipment, unknown_motor
from maintops_ai.tools.schemas import FindSimilarIncidents

INCIDENT_STOPWORDS = {"a", "an", "and", "at", "after", "the", "of", "on", "in", "is", "to", "for", "with",
                      "motor", "high", "over", "during", "while", "rising"}


def find_similar_incidents(args: FindSimilarIncidents) -> dict:
    """Rank past incidents by shared symptom words, with a bonus for the same model or manufacturer."""
    def words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in INCIDENT_STOPWORDS and len(w) > 2}

    query = words(args.symptoms)
    with closing(connect_read_only()) as conn:
        eq = None
        if args.motor_id:
            eq = load_equipment(conn, args.motor_id)
            if eq is None:
                return unknown_motor(conn, args.motor_id)
        incidents = [dict(r) for r in conn.execute("SELECT * FROM incidents")]

    scored = []
    for inc in incidents:
        overlap = query & words(inc["symptoms"] + " " + inc["root_cause"])
        if not overlap:
            continue
        score = len(overlap) / len(query)
        if eq and inc["model"] == eq["model"]:
            score += 0.5
        elif eq and inc["manufacturer"] == eq["manufacturer"]:
            score += 0.2
        scored.append((round(score, 2), sorted(overlap), inc))
    scored.sort(key=lambda s: (-s[0], s[2]["occurred_on"]))

    if not scored:
        return {"incidents": [], "message": "No past incidents share these symptoms."}
    return {
        "incidents": [{**inc, "similarity": score, "matched_words": matched}
                      for score, matched, inc in scored[:args.limit]],
        "note": "Simulated maintenance history.",
    }
