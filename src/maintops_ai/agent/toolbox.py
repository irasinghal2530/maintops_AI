"""
Every tool the agent can call, and how it runs. Arguments are validated before anything runs,
and failures come back as {"error": ...} rather than exceptions, so the agent can tell the
engineer what went wrong.

  get_equipment          motor ID -> registry entry, ratings, alarm limits, applicable manual
  get_sensor_history     motor ID, signals, days -> readings (daily mean and max, or hourly for <= 3 days)
  analyze_sensor_trends  motor ID, signals, days -> summaries, limit violations, drift
  find_similar_incidents symptoms (+ motor) -> past incidents ranked by similarity
  search_manuals         question (+ motor or manual) -> cited manual excerpts
  draft_work_order       evidence and actions -> a draft for approval; nothing is saved
"""

from pydantic import ValidationError

from maintops_ai.agent.manual_search import ManualSearch, SearchManuals
from maintops_ai.tools.incidents import find_similar_incidents
from maintops_ai.tools.registry import get_equipment
from maintops_ai.tools.schemas import (
    AnalyzeSensorTrends,
    DraftWorkOrder,
    FindSimilarIncidents,
    GetEquipment,
    GetSensorHistory,
)
from maintops_ai.tools.sensors import analyze_sensor_trends, get_sensor_history
from maintops_ai.tools.work_orders import draft_work_order


class ToolBox:
    """Name -> (argument model, function, description) for every tool, and safe execution."""

    def __init__(self):
        self.manual_search = ManualSearch()
        self.tools = {
            "get_equipment": (GetEquipment, get_equipment,
                              "Look up a motor in the equipment registry: model, ratings, alarm limits, "
                              "and which manual applies to it."),
            "get_sensor_history": (GetSensorHistory, get_sensor_history,
                                   "Raw sensor readings for a motor: hourly for up to 3 days, daily mean and max "
                                   "for longer windows. Use analyze_sensor_trends for statistics, maxima and limits."),
            "analyze_sensor_trends": (AnalyzeSensorTrends, analyze_sensor_trends,
                                      "Statistics for a motor's sensor signals over a window: mean, min, max, "
                                      "latest, slope per day, hours above alarm limit, and drift above the "
                                      "motor's normal level."),
            "find_similar_incidents": (FindSimilarIncidents, find_similar_incidents,
                                       "Search past maintenance incidents by symptoms; with a motor ID, "
                                       "incidents on the same model rank first."),
            "search_manuals": (SearchManuals, self.manual_search,
                               "Search the manufacturer manuals for procedures, limits, troubleshooting "
                               "and specifications. Give motor_id to search only that motor's manual."),
            "draft_work_order": (DraftWorkOrder, draft_work_order,
                                 "Prepare a work order draft for an engineer to approve. Does not save or "
                                 "create anything."),
        }

    def run(self, name: str, raw_args: dict) -> dict:
        if name not in self.tools:
            return {"error": f"Unknown tool '{name}'."}
        model, function, _ = self.tools[name]
        try:
            args = model.model_validate(raw_args or {})
        except ValidationError as error:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
            return {"error": f"Invalid arguments for {name}: {problems}"}
        try:
            return function(args)
        except Exception as error:  # a tool failure is reported to the agent, not raised
            return {"error": f"{name} failed: {type(error).__name__}: {error}"}

    def close(self):
        self.manual_search.close()
