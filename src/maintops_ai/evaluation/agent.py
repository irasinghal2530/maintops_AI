"""
Evaluate the tool-calling agent on hand-checked questions (config.AGENT_QUESTIONS_FILE).

Each question is scored on three things:
  tools     every required tool was called and returned without error, and manual-only
            questions used no equipment or sensor tools (manual vs equipment routing)
  correct   the answer contains every expected fact; for missing-data and unanswerable
            questions, it says the data or answer isn't there (any one of must_say)
  grounded  every number in the answer appears in a tool result or the question, so no
            value was made up. Single-digit integers are ignored (list numbers, "3 months").

Question fields: id, kind, question, required_tools, answer_facts and/or must_say.
Facts and must_say wordings are compared like the Stage 1 facts: case, spaces, dashes and
thousands separators ignored.

Usage: uv run maintops-ai eval agent [question IDs]
"""

import json
import re
from datetime import datetime

from maintops_ai.agent.agent import AgentCache, ToolAgent
from maintops_ai.config import AGENT_CACHE_FILE, AGENT_QUESTIONS_FILE, LLM_MODEL, RESULTS_DIR
from maintops_ai.evaluation.answers import missing_facts, normalize_fact
from maintops_ai.llm import DailyQuotaExceeded

MIN_TOOL_RATE = 0.9
MIN_CORRECT_RATE = 0.8
MIN_GROUNDED_RATE = 0.9
MIN_MISSING_HANDLED_RATE = 1.0  # missing data must always be reported, never guessed

DATA_TOOLS = {"get_equipment", "get_sensor_history", "analyze_sensor_trends", "find_similar_incidents", "draft_work_order"}
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?|\d+(?:\.\d+)?")  # "30-33" is a range, not -33


def numbers(text: str) -> set[float]:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,300 -> 1300
    return {float(n) for n in NUMBER.findall(text)}


def unsupported_numbers(answer: str, sources: str) -> list[float]:
    """Numbers in the answer found nowhere in the sources, allowing rounding to 0 or 1 decimals."""
    known = numbers(sources)
    known |= {round(n) for n in known} | {round(n, 1) for n in known} | {abs(n) for n in known}
    return sorted(n for n in numbers(answer)
                  if n not in known and not (n.is_integer() and abs(n) < 10))


def check_tools(result: dict, item: dict) -> list[str]:
    """
    Required tools must have run without error, except for missing-data questions,
    where the error (unknown motor, no sensors) is the expected result.
    """
    problems = []
    calls = {s["tool"] for s in result["trace"]
             if item["kind"] == "missing" or "error" not in s["result"]}
    for tool in item["required_tools"]:
        if tool not in calls:
            problems.append(f"no {'' if item['kind'] == 'missing' else 'successful '}{tool} call")
    if item["kind"] == "manual":
        used = DATA_TOOLS & {s["tool"] for s in result["trace"]}
        if used:
            problems.append(f"manual question used {sorted(used)}")
    return problems


def check(result: dict, item: dict) -> dict:
    answer = re.sub(r"[`*]", "", result["answer"])  # markdown: `1` hour, **64.1 °C**
    tool_problems = check_tools(result, item)

    content_problems = []
    missing = missing_facts(answer, item)
    if missing:
        content_problems.append("answer lacks " + "; ".join(f"'{m}'" for m in missing))
    if "must_say" in item and not any(normalize_fact(w) in normalize_fact(answer) for w in item["must_say"]):
        content_problems.append("didn't say the data or answer is missing")
    if result["stopped"]:
        content_problems.append(f"stopped: {result['stopped']}")

    sources = item["question"] + json.dumps([s["result"] for s in result["trace"]])
    invented = unsupported_numbers(answer, sources)
    grounding_problems = [f"numbers not in any tool result: {invented}"] if invented else []

    return {
        "tools_ok": not tool_problems,
        "correct": not content_problems,
        "grounded": not grounding_problems,
        "problems": tool_problems + content_problems + grounding_problems,
    }


def rate(results: list[dict], key: str) -> float:
    return sum(r[key] for r in results) / len(results) if results else 0.0


def summarize(results: list[dict]) -> dict:
    missing = [r for r in results if r["kind"] == "missing"]
    summary = {
        "questions": len(results),
        "tool_selection_rate": rate(results, "tools_ok"),
        "correct_rate": rate(results, "correct"),
        "grounded_rate": rate(results, "grounded"),
        "missing_handled_rate": rate(missing, "correct"),
        "mean_tool_calls": sum(r["tool_calls"] for r in results) / len(results) if results else 0,
        "by_kind": {},
    }
    for kind in dict.fromkeys(r["kind"] for r in results):
        group = [r for r in results if r["kind"] == kind]
        summary["by_kind"][kind] = {
            "questions": len(group),
            "tools_ok": sum(r["tools_ok"] for r in group),
            "correct": sum(r["correct"] for r in group),
            "grounded": sum(r["grounded"] for r in group),
        }
    return summary


def validate_all(only: list[str] | None = None) -> bool:
    questions = json.loads(AGENT_QUESTIONS_FILE.read_text(encoding="utf-8"))
    if only:
        questions = [q for q in questions if q["id"] in only]
    agent = ToolAgent(cache=AgentCache(AGENT_CACHE_FILE))
    results, complete = [], True

    try:
        for item in questions:
            try:
                result = agent.run(item["question"])
            except DailyQuotaExceeded:
                print("\nDaily API quota used up: saving the questions answered so far. Re-run tomorrow;"
                      " cached turns are reused.")
                complete = False
                break
            verdict = check(result, item)
            tools = [s["tool"] + ("!" if "error" in s["result"] else "") for s in result["trace"]]
            mark = "OK  " if verdict["tools_ok"] and verdict["correct"] and verdict["grounded"] else "FAIL"
            print(f"{mark} {item['id']:<3} {item['kind']:<13} tools={tools}")
            for problem in verdict["problems"]:
                print(f"       - {problem}")
            results.append({**item, **verdict, "answer": result["answer"], "trace": result["trace"],
                            "tool_calls": len(result["trace"]), "stopped": result["stopped"]})
    finally:
        agent.close()

    summary = summarize(results)
    passed = complete and (
        summary["tool_selection_rate"] >= MIN_TOOL_RATE
        and summary["correct_rate"] >= MIN_CORRECT_RATE
        and summary["grounded_rate"] >= MIN_GROUNDED_RATE
        and summary["missing_handled_rate"] >= MIN_MISSING_HANDLED_RATE
    )

    print(f"\nTool selection {summary['tool_selection_rate']:.0%}, correct {summary['correct_rate']:.0%}, "
          f"grounded {summary['grounded_rate']:.0%}, missing data handled {summary['missing_handled_rate']:.0%}, "
          f"{summary['mean_tool_calls']:.1f} tool calls per question")
    for kind, s in summary["by_kind"].items():
        print(f"  {kind:<14} tools {s['tools_ok']}/{s['questions']}  correct {s['correct']}/{s['questions']}"
              f"  grounded {s['grounded']}/{s['questions']}")

    out = RESULTS_DIR / f"agent_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": LLM_MODEL, "complete": complete, "summary": summary, "results": results},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out}\nValidation {'OK' if passed else 'FAILED'}")
    return passed
