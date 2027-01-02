"""Stage 2 tools, analytics and agent scoring. No LLM calls; tool tests use a temporary simulated database."""

import numpy as np
import pytest

from maintops_ai.agent.toolbox import ToolBox
from maintops_ai.equipment import database, simulate
from maintops_ai.evaluation.agent import check, unsupported_numbers
from maintops_ai.tools import analytics


@pytest.fixture(scope="module", autouse=True)
def sim_db(tmp_path_factory):
    """Build the simulated database in a temp folder and point the tools at it."""
    path = tmp_path_factory.mktemp("db") / "maintops.db"
    mp = pytest.MonkeyPatch()
    mp.setattr(simulate, "EQUIPMENT_DB", path)
    simulate.build()
    mp.setattr(database, "EQUIPMENT_DB", path)
    yield path
    mp.undo()


def run(name, **args):
    return ToolBox().run(name, args)


# ---------- analytics ----------

def test_rolling_median_ignores_single_spike():
    values = np.ones(48)
    values[30] = 100
    assert analytics.rolling_median(values, 24).max() == 1


def test_trend_flags_sustained_drift_only():
    rng = np.random.default_rng(0)
    base = 50 + rng.normal(0, 0.5, 400)
    drifting = base.copy()
    drifting[300:] += 10
    assert not analytics.trend_flags({"winding_temp_c": base})["winding_temp_c"].any()
    flags = analytics.trend_flags({"winding_temp_c": drifting})["winding_temp_c"]
    assert flags[350:].all() and not flags[:300].any()


def test_trend_needs_a_baseline():
    assert analytics.trend_flags({"winding_temp_c": np.ones(100)}) == {}


def test_slope_per_day():
    assert analytics.slope_per_day(np.arange(48, dtype=float)) == pytest.approx(24)


# ---------- tools ----------

def test_get_equipment_and_unknown_motor():
    eq = run("get_equipment", motor_id="M-104")
    assert eq["model"] == "M3BP 250SMA 4" and eq["applicable_manual"]["id"] == "maint_data"
    missing = run("get_equipment", motor_id="M-999")
    assert "error" in missing and "M-104" in missing["known_motor_ids"]


def test_invalid_arguments_are_rejected_before_running():
    assert "Invalid arguments" in run("get_equipment", motor_id="104; DROP TABLE equipment")["error"]
    assert "Invalid arguments" in run("analyze_sensor_trends", motor_id="M-104", days=365)["error"]
    assert "Invalid arguments" in run("get_sensor_history", motor_id="M-104", signals=["oil_pressure"])["error"]
    assert "Unknown tool" in run("delete_everything")["error"]


def test_missing_data_is_reported_not_guessed():
    assert "no condition-monitoring" in run("get_sensor_history", motor_id="M-107")["error"]
    offline = run("analyze_sensor_trends", motor_id="M-106", days=7)
    assert "offline" in offline["error"] and offline["latest_reading"].startswith("2026-12-12")
    assert offline["last_known_values"]["bearing_temp_c"] < 60  # the real last value, to quote instead of guessing
    partial = run("analyze_sensor_trends", motor_id="M-106", days=14)
    assert "Only 144 of 336" in partial["warning"]


def test_simulated_faults_show_up_in_the_analysis():
    m104 = run("analyze_sensor_trends", motor_id="M-104", signals=["winding_temp_c", "current_a"], days=7)
    assert m104["signals"]["winding_temp_c"]["hours_above_limit"] > 0
    assert m104["signals"]["winding_temp_c"]["drift_detected_from"]
    assert m104["signals"]["current_a"]["hours_above_limit"] == 0  # cooling fault: current stays normal
    healthy = run("analyze_sensor_trends", motor_id="M-108", days=7)
    assert healthy["findings"] == ["No limit violations or drift detected."]


def test_long_history_is_returned_as_daily_mean_and_max():
    hist = run("get_sensor_history", motor_id="M-105", signals=["vibration_mm_s"], days=10)
    assert hist["resolution"].startswith("daily") and len(hist["readings"]) == 10
    day = hist["readings"][-1]["vibration_mm_s"]
    assert day["max"] >= day["mean"]
    assert run("get_sensor_history", motor_id="M-105", days=2)["resolution"] == "hourly"


def test_similar_incidents_prefer_same_model():
    found = run("find_similar_incidents", symptoms="vibration rising, bearing temperature rising", motor_id="M-105")
    assert found["incidents"][0]["incident_id"] == "INC-2024-017"
    assert run("find_similar_incidents", symptoms="purple smoke unicorn")["incidents"] == []


def test_work_order_is_only_a_draft():
    draft = run("draft_work_order", motor_id="M-104", title="Clean fan cover", priority="high",
                problem="Winding temperature above 130 C limit", actions=["Clean fan cover"],
                evidence=["analyze_sensor_trends"])
    assert draft["saved"] is False and "approval" in draft["status"]


def test_tools_cannot_write(sim_db):
    conn = database.connect_read_only(sim_db)
    with pytest.raises(Exception):
        conn.execute("DELETE FROM equipment")
    conn.close()


# ---------- agent scoring ----------

def test_unsupported_numbers_allows_rounding_and_small_integers():
    sources = '{"max": 134.72, "limit": 130.0, "count": 1300}'
    assert unsupported_numbers("Max 134.7 °C (135), limit 130, 1,300 A, step 3", sources) == []
    assert unsupported_numbers("It reached 141.2 °C", sources) == [141.2]
    # A page range is not a negative number; a real minus sign still counts
    assert unsupported_numbers("[manual: Baldor, pp. 130-134]", '{"pages": [130, 134]}') == []
    assert unsupported_numbers("from -20 °C", '{"text": "-20 °C"}') == []


def test_check_scores_routing_facts_and_grounding():
    item = {"question": "Range?", "kind": "manual", "required_tools": ["search_manuals"], "answer_facts": ["40"]}
    good = {"answer": "From -20 to 40 °C", "stopped": None,
            "trace": [{"tool": "search_manuals", "args": {}, "result": {"excerpts": ["-20 °C to +40 °C"]}}]}
    assert check(good, item) == {"tools_ok": True, "correct": True, "grounded": True, "problems": []}
    routed_wrong = {**good, "trace": good["trace"] + [{"tool": "get_equipment", "args": {}, "result": {}}]}
    assert not check(routed_wrong, item)["tools_ok"]


def test_missing_data_questions_accept_the_expected_tool_error():
    item = {"question": "Temperature of M-999?", "kind": "missing", "required_tools": ["get_equipment"],
            "must_say": ["no motor"]}
    result = {"answer": "There is **no motor** M-999.", "stopped": None,
              "trace": [{"tool": "get_equipment", "args": {}, "result": {"error": "No motor with ID M-999"}}]}
    assert check(result, item)["problems"] == []
