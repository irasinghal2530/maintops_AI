import json
import sys
from datetime import datetime

from maintops_ai.config import ANSWER_RETRIEVAL_METHOD, LLM_MODEL, QUESTIONS_FILE
from maintops_ai.generation.generator import AnswerGenerator
from maintops_ai.retrieval.retrieval_validator import RESULTS_DIR, is_hit

# Questions the manuals cannot answer: the model must say NOT_FOUND instead of guessing
OUT_OF_SCOPE = [
    "What is the wheel nut torque for a Tesla Model 3?",
    "How do I reset the password on my office Wi-Fi router?",
]

# Share of answerable questions that must get a grounded answer
MIN_GROUNDED_RATE = 0.8


def check_answer(result: dict, item: dict) -> list[str]:
    """Problems with one answer to an answerable question (empty list = good)."""
    problems = []
    if not result["found"]:
        problems.append("said not found")
    if not result["citations"]:
        problems.append("no citations")
    cited = [result["chunks"][c["n"] - 1] for c in result["citations"]]
    if result["citations"] and not any(is_hit(chunk, item) for chunk in cited):
        problems.append("cites no chunk containing the expected answer")
    return problems


def check_out_of_scope(result: dict) -> list[str]:
    """Problems with an answer to a question the manuals can't answer."""
    return [] if not result["found"] and not result["citations"] else ["answered instead of saying not found"]


def validate_all(limit: int | None = None) -> bool:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))[:limit]
    generator = AnswerGenerator()
    records = []

    print(f"=== ANSWERABLE ({len(questions)}) ===")
    for item in questions:
        result = generator.answer(item["question"], source=item.get("source"))
        problems = check_answer(result, item)
        print(f"{'OK  ' if not problems else 'FAIL'} {item['question']}" + (f"  -> {', '.join(problems)}" if problems else ""))
        records.append({**result, "kind": "answerable", "answer_text": item.get("answer_text"), "problems": problems})

    print(f"\n=== OUT OF SCOPE ({len(OUT_OF_SCOPE)}) ===")
    for question in OUT_OF_SCOPE:
        result = generator.answer(question)
        problems = check_out_of_scope(result)
        print(f"{'OK  ' if not problems else 'FAIL'} {question}" + (f"  -> {', '.join(problems)}" if problems else ""))
        records.append({**result, "kind": "out_of_scope", "problems": problems})

    generator.close()

    answerable = [r for r in records if r["kind"] == "answerable"]
    grounded = sum(not r["problems"] for r in answerable)
    refused = sum(not r["problems"] for r in records if r["kind"] == "out_of_scope")
    summary = {
        "grounded": f"{grounded}/{len(answerable)}",
        "grounded_rate": round(grounded / len(answerable), 3),
        "out_of_scope_refused": f"{refused}/{len(OUT_OF_SCOPE)}",
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"answers_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    run = {
        "llm_model": LLM_MODEL,
        "retrieval_method": ANSWER_RETRIEVAL_METHOD,
        "questions_file": QUESTIONS_FILE.name,
        "summary": summary,
        # Chunk text is already in the retrieval results; keep only IDs here to stay readable
        "answers": [{**r, "chunks": [c["chunk_id"] for c in r["chunks"]]} for r in records],
    }
    out_file.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nGrounded answers: {summary['grounded']}  |  out-of-scope refused: {summary['out_of_scope_refused']}")
    print(f"Saved to {out_file}")

    ok = summary["grounded_rate"] >= MIN_GROUNDED_RATE and refused == len(OUT_OF_SCOPE)
    print("Validation OK" if ok else "Validation FAILED")
    return ok


if __name__ == "__main__":
    # Usage: python -m maintops_ai.generation.answer_validator [N]
    # N = only the first N questions (each question is one LLM call; free keys have a daily limit)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    sys.exit(0 if validate_all(limit) else 1)
