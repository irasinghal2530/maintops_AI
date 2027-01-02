import json
from datetime import datetime

from maintops_ai.config import EMBEDDING_MODEL, QUESTIONS_FILE, RERANKER_MODEL, RESULTS_DIR, SPARSE_MODEL
from maintops_ai.evaluation.metrics import mean, recall, reciprocal_rank
from maintops_ai.rag.retriever import METHODS, RERANK_CANDIDATES, RRF_K, Retriever, TOP_K

# Depth for MRR: how far down the ranking a first relevant chunk still counts
MRR_K = 10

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


def load_questions() -> list[dict]:
    """
    The evaluation questions. Each one has a kind (default "single"):
      single       - answered by one chunk of the manual named in "source"
      comparison   - needs a chunk from each of several manuals (no "source": searches all)
      unanswerable - the manuals don't say; the assistant must refuse (not used for retrieval)
    """
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    for item in questions:
        item.setdefault("kind", "single")
        if item["kind"] != "unanswerable" and not (answer_parts(item) or item.get("expected_pages")):
            raise ValueError(f"needs answer_text or expected_pages: {item['question']}")
    return questions


def answer_parts(item: dict) -> list[list[str]]:
    """
    answer_text as a list of parts, each a list of accepted (normalized) wordings.
      "text"                    one part: the chunk must contain it
      ["text a", "text b"]      two parts, e.g. one from each manual: both must be retrieved
      ["text a", ["b1", "b2"]]  a part can list wordings that are each enough, for a fact
                                that more than one chunk states
    """
    answer = item.get("answer_text") or []
    parts = [answer] if isinstance(answer, str) else answer
    parts = [[part] if isinstance(part, str) else part for part in parts]
    return [wordings for wordings in ([normalize(w) for w in part if w.strip()] for part in parts) if wordings]


def part_ranks(results: list[dict], item: dict) -> list[int | None]:
    """
    For each part of the answer, the rank (1 = best) of the first chunk holding it, or None.
    Questions without answer_text have one part: any chunk on an expected page.
    """
    parts = answer_parts(item)
    if not parts:
        expected = set(item["expected_pages"])
        return [next((rank for rank, r in enumerate(results, start=1) if set(r["pages"]) & expected), None)]
    texts = [normalize(r["text"]) for r in results]
    return [next((rank for rank, text in enumerate(texts, start=1) if any(w in text for w in wordings)), None)
            for wordings in parts]


def first_correct_rank(results: list[dict], item: dict) -> int | None:
    """Rank at which the results first hold the whole answer (its last part), or None if they never do."""
    ranks = part_ranks(results, item)
    return None if None in ranks else max(ranks)


def retrieval_metrics(retriever: Retriever, item: dict, method: str) -> tuple[list[dict], dict]:
    """
    The chunks the LLM would get for a question, and their recall@5 and reciprocal rank@10.
    A comparison gets TOP_K chunks per manual, interleaved: already 10 for two manuals. For one
    manual the ranking is fetched to MRR_K, and its first TOP_K are what the LLM gets.
    """
    several = isinstance(item.get("source"), list)
    ranking = retriever.search(item["question"], top_k=TOP_K if several else MRR_K,
                               source=item.get("source"), method=method)
    context = ranking if several else ranking[:TOP_K]
    return context, {
        "recall_at_5": recall(part_ranks(context, item)),
        "reciprocal_rank_at_10": reciprocal_rank(part_ranks(ranking[:MRR_K], item)),
    }


def score(question_results: list[dict]) -> dict:
    """Recall@5, MRR@10, and the hit rate: the share of questions whose whole answer was retrieved."""
    total = len(question_results)
    hits = sum(1 for q in question_results if q["hit"])
    return {
        "questions": total,
        "hits": hits,
        "hit_rate": round(hits / total, 3),
        "recall_at_5": round(mean([q["recall_at_5"] for q in question_results]), 3),
        "mrr_at_10": round(mean([q["reciprocal_rank_at_10"] for q in question_results]), 3),
    }


def evaluate(retriever: Retriever, questions: list[dict], method: str) -> dict:
    """Ask every answerable question with one method; return scores and every retrieved chunk."""
    print(f"\n=== {method.upper()} ===")
    question_results = []

    for item in questions:
        if item["kind"] == "unanswerable":
            continue
        results, metrics = retrieval_metrics(retriever, item, method)
        rank = first_correct_rank(results, item)

        if rank:
            print(f"HIT  (rank {rank}) {item['question']}")
        else:
            found = [f"{r['source']} p{r['pages']}" for r in results]
            expected = f"answer {item['answer_text']}" if item.get("answer_text") else f"pages {item['expected_pages']}"
            print(f"MISS {item['question']}  expected {expected}, got {found}")

        question_results.append({
            "question": item["question"],
            "kind": item["kind"],
            "source": item.get("source"),
            "expected_pages": item.get("expected_pages"),
            "answer_text": item.get("answer_text"),
            "hit": rank is not None,
            "rank": rank,
            **metrics,
            "results": [
                {
                    "rank": i,
                    "score": round(r["score"], 4),
                    "chunk_id": r["chunk_id"],
                    "source": r["source"],
                    "section": r["section"],
                    "pages": r["pages"],
                    "text": r["text"],
                }
                for i, r in enumerate(results, start=1)
            ],
        })

    kinds = sorted({q["kind"] for q in question_results})
    return {
        "method": method,
        "questions_file": QUESTIONS_FILE.name,
        "model": MODEL_FOR_METHOD[method],
        "top_k": TOP_K,
        "summary": score(question_results),
        "summary_by_kind": {k: score([q for q in question_results if q["kind"] == k]) for k in kinds},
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
        by_kind = ", ".join(f"{k} {v['hits']}/{v['questions']}" for k, v in run["summary_by_kind"].items())
        print(f"{run['method']:>14}: recall@{TOP_K} {s['recall_at_5']:.1%}, MRR@{MRR_K} {s['mrr_at_10']:.3f}, "
              f"whole answer found {s['hits']}/{s['questions']}  [{by_kind}]")


def validate_all(methods: list[str]) -> bool:
    questions = load_questions()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    retriever = Retriever()
    runs = [evaluate(retriever, questions, method) for method in methods]
    retriever.close()

    print()
    for run in runs:
        save_run(run, timestamp)
    print_comparison(runs)

    return all(run["summary"]["hit_rate"] >= MIN_HIT_RATE for run in runs)
