import json
import sys
from datetime import datetime

from maintops_ai.config import EMBEDDING_MODEL, EVAL_DIR, QUESTIONS_FILE, RERANKER_MODEL, SPARSE_MODEL
from maintops_ai.retrieval.retriever import METHODS, RERANK_CANDIDATES, RRF_K, Retriever, TOP_K

RESULTS_DIR = EVAL_DIR / "results"

# Share of questions that must find a correct chunk in the top results
MIN_HIT_RATE = 0.8

MODEL_FOR_METHOD = {
    "dense": EMBEDDING_MODEL,
    "sparse": SPARSE_MODEL,
    "hybrid": f"{EMBEDDING_MODEL} + {SPARSE_MODEL}, RRF k={RRF_K}",
    "hybrid_rerank": f"hybrid top {RERANK_CANDIDATES} reranked by {RERANKER_MODEL}",
}


def normalize(text: str) -> str:
    """Lowercase and collapse all whitespace (including line breaks) to single spaces."""
    return " ".join(text.lower().split())


def is_hit(result: dict, item: dict) -> bool:
    """True if the chunk contains answer_text; questions without one fall back to the page check."""
    answer = normalize(item.get("answer_text") or "")
    if answer:
        return answer in normalize(result["text"])
    return bool(set(result["pages"]) & set(item["expected_pages"]))


def first_correct_rank(results: list[dict], item: dict) -> int | None:
    """Rank (1 = best) of the first result that is a hit, or None if no result is."""
    for rank, result in enumerate(results, start=1):
        if is_hit(result, item):
            return rank
    return None


def evaluate(retriever: Retriever, questions: list[dict], method: str) -> dict:
    """Ask every question with one method; return scores and every retrieved chunk."""
    print(f"\n=== {method.upper()} ===")
    question_results = []

    for item in questions:
        results = retriever.search(item["question"], top_k=TOP_K, source=item.get("source"), method=method)
        rank = first_correct_rank(results, item)

        if rank:
            print(f"HIT  (rank {rank}) {item['question']}")
        else:
            found = [r["pages"] for r in results]
            answer = f"answer '{item['answer_text']}' on " if item.get("answer_text") else ""
            print(f"MISS {item['question']}  expected {answer}pages {item['expected_pages']}, got pages {found}")

        question_results.append({
            "question": item["question"],
            "expected_pages": item["expected_pages"],
            "answer_text": item.get("answer_text"),
            "hit": rank is not None,
            "rank": rank,
            "results": [
                {
                    "rank": i,
                    "score": round(r["score"], 4),
                    "chunk_id": r["chunk_id"],
                    "section": r["section"],
                    "pages": r["pages"],
                    "text": r["text"],
                }
                for i, r in enumerate(results, start=1)
            ],
        })

    total = len(question_results)
    hits = sum(1 for q in question_results if q["hit"])
    # MRR: how high the first correct result is ranked on average (1.0 = always first)
    mrr = sum(1 / q["rank"] for q in question_results if q["rank"]) / total

    return {
        "method": method,
        "questions_file": QUESTIONS_FILE.name,
        "model": MODEL_FOR_METHOD[method],
        "top_k": TOP_K,
        "summary": {"questions": total, "hits": hits, "hit_rate": round(hits / total, 3), "mrr": round(mrr, 3)},
        "questions": question_results,
    }


def save_run(run: dict, timestamp: str) -> None:
    """Save one method's run to data/eval/results/retrieval_<method>_<timestamp>.json."""
    output_path = RESULTS_DIR / f"retrieval_{run['method']}_{timestamp}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"run_at": timestamp, **run}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {output_path}")


def print_comparison(runs: list[dict]) -> None:
    """Side-by-side: rank of the first correct chunk for each question and method."""
    methods = [run["method"] for run in runs]
    print("\n=== COMPARISON (rank of first correct chunk, - = not in top 5) ===")
    print("".join(f"{m:>14}" for m in methods) + "  question")
    for i, item in enumerate(runs[0]["questions"]):
        ranks = [run["questions"][i]["rank"] for run in runs]
        print("".join(f"{(r or '-'):>14}" for r in ranks) + f"  {item['question']}")

    print()
    for run in runs:
        s = run["summary"]
        print(f"{run['method']:>14}: hit rate @{TOP_K} {s['hit_rate']:.0%} ({s['hits']}/{s['questions']}), MRR {s['mrr']:.2f}")


def validate_all(methods: list[str]) -> bool:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    retriever = Retriever()
    runs = [evaluate(retriever, questions, method) for method in methods]
    retriever.close()

    print()
    for run in runs:
        save_run(run, timestamp)
    print_comparison(runs)

    return all(run["summary"]["hit_rate"] >= MIN_HIT_RATE for run in runs)


if __name__ == "__main__":
    # Usage: python -m maintops_ai.retrieval.retrieval_validator           (all methods)
    #        python -m maintops_ai.retrieval.retrieval_validator sparse    (one method)
    chosen = sys.argv[1:] or list(METHODS)
    raise SystemExit(0 if validate_all(chosen) else 1)
