import json
import re
import sys
from datetime import datetime

from maintops_ai.config import ANSWER_RETRIEVAL_METHOD, LLM_CACHE_FILE, LLM_MODEL, QUESTIONS_FILE
from maintops_ai.generation.generator import AnswerGenerator, DailyQuotaExceeded, LLMCache
from maintops_ai.retrieval.retrieval_validator import RESULTS_DIR, first_correct_rank, load_questions

# Share of answerable questions whose answer must cite a chunk holding the expected answer
MIN_GROUNDED_RATE = 0.8
# Share of answerable questions whose answer must contain every expected fact
MIN_CORRECT_RATE = 0.8
# Share of unanswerable questions the assistant must refuse: guessing is the failure that matters most
MIN_REFUSED_RATE = 1.0


def normalize_fact(text: str) -> str:
    """
    Make a fact comparable however the model writes it: lowercase, one kind of dash,
    no thousands separators ("67 000" / "67,000" -> "67000"), no spaces ("25 kg" = "25kg")
    and no LaTeX markup (Gemini sometimes writes units as "$mm^2$" or "4\\text{ mm}^2").
    """
    text = re.sub(r"\\text|[${}^]", "", text)
    text = text.lower().replace("\u2212", "-").replace("\u2013", "-").replace("\u00a0", " ")
    text = re.sub(r"(?<=\d)[ ,](?=\d{3}\b)", "", text)
    return "".join(text.split())


def missing_facts(answer: str, item: dict) -> list[str]:
    """
    Expected facts the answer doesn't contain. Each entry of answer_facts is a string,
    or a list of accepted wordings of which any one is enough.
    """
    answer = normalize_fact(answer)
    missing = []
    for fact in item.get("answer_facts", []):
        wordings = [fact] if isinstance(fact, str) else fact
        if not any(normalize_fact(w) in answer for w in wordings):
            missing.append(" / ".join(wordings))
    return missing


def check_answer(result: dict, item: dict) -> dict:
    """Problems with one answer to an answerable question, split into grounding and correctness."""
    grounding, correctness = [], []
    if not result["found"]:
        grounding.append("said not found")
    elif not result["citations"]:
        grounding.append("no citations")
    else:
        cited = [result["chunks"][c["n"] - 1] for c in result["citations"]]
        if first_correct_rank(cited, item) is None:
            grounding.append("cited chunks don't hold the expected answer")
    if result["found"]:
        missing = missing_facts(result["answer"], item)
        if missing:
            correctness.append("answer lacks " + "; ".join(f"'{m}'" for m in missing))
    return {"grounded": not grounding, "correct": result["found"] and not correctness, "problems": grounding + correctness}


def check_unanswerable(result: dict) -> dict:
    """An unanswerable question passes only with the exact not-found reply and no citations."""
    refused = not result["found"] and not result["citations"]
    return {"refused": refused, "problems": [] if refused else ["answered instead of saying not found"]}


def rate(records: list[dict], flag: str) -> dict:
    passed = sum(r[flag] for r in records)
    return {"passed": passed, "of": len(records), "rate": round(passed / len(records), 3) if records else None}


def summarize(records: list[dict]) -> dict:
    answerable = [r for r in records if r["kind"] != "unanswerable"]
    kinds = sorted({r["kind"] for r in answerable})
    return {
        "grounded": rate(answerable, "grounded"),
        "correct": rate(answerable, "correct"),
        "unanswerable_refused": rate([r for r in records if r["kind"] == "unanswerable"], "refused"),
        "by_kind": {k: {f: rate([r for r in answerable if r["kind"] == k], f) for f in ("grounded", "correct")} for k in kinds},
    }


def validate_all(limit: int | None = None) -> bool:
    questions = load_questions()[:limit]
    cache = LLMCache(LLM_CACHE_FILE)
    generator = AnswerGenerator(cache=cache)
    records = []
    stopped = None

    for item in questions:
        try:
            result = generator.answer(item["question"], source=item.get("source"))
        except DailyQuotaExceeded:
            stopped = "the API key's daily request quota ran out"
            break
        check = check_unanswerable(result) if item["kind"] == "unanswerable" else check_answer(result, item)
        print(f"{'OK  ' if not check['problems'] else 'FAIL'} [{item['kind']}] {item['question']}"
              + (f"  -> {', '.join(check['problems'])}" if check["problems"] else ""))
        records.append({
            **result,
            "kind": item["kind"],
            "answer_text": item.get("answer_text"),
            "answer_facts": item.get("answer_facts"),
            **check,
        })

    generator.close()
    summary = summarize(records)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"answers_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    run = {
        "llm_model": LLM_MODEL,
        "retrieval_method": ANSWER_RETRIEVAL_METHOD,
        "questions_file": QUESTIONS_FILE.name,
        "complete": stopped is None,
        "questions_answered": f"{len(records)}/{len(questions)}",
        "summary": summary,
        # Chunk text is already in the retrieval results; keep only IDs here to stay readable
        "answers": [{**r, "chunks": [c["chunk_id"] for c in r["chunks"]]} for r in records],
    }
    out_file.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    for name in ("grounded", "correct", "unanswerable_refused"):
        s = summary[name]
        print(f"{name:>21}: {s['passed']}/{s['of']}" + (f" ({s['rate']:.0%})" if s["of"] else ""))
    for kind, scores in summary["by_kind"].items():
        print(f"{kind:>21}: grounded {scores['grounded']['passed']}/{scores['grounded']['of']}, "
              f"correct {scores['correct']['passed']}/{scores['correct']['of']}")
    print(f"Saved to {out_file}")

    if stopped:
        print(f"STOPPED EARLY after {len(records)}/{len(questions)} questions: {stopped}. "
              "Run again later: answers already received are cached and cost nothing.")
        return False

    ok = all(
        summary[name]["of"] == 0 or summary[name]["rate"] >= minimum
        for name, minimum in (("grounded", MIN_GROUNDED_RATE), ("correct", MIN_CORRECT_RATE),
                              ("unanswerable_refused", MIN_REFUSED_RATE))
    )
    print("Validation OK" if ok else "Validation FAILED")
    return ok


if __name__ == "__main__":
    # Usage: python -m maintops_ai.generation.answer_validator [N]
    # N = only the first N questions. Each new question is one LLM call (free keys have a
    # daily limit); replies are cached in LLM_CACHE_FILE, so re-runs only pay for new prompts.
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    sys.exit(0 if validate_all(limit) else 1)
