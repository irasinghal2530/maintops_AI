"""
The RAG scorecard and its comparison with a saved baseline.

  recall_at_5         share of the required answer parts found in the chunks given to the LLM
                      (top 5; for a comparison, the top 5 of each manual), averaged over questions
  mrr_at_10           1 / rank of the first relevant chunk in the top 10 (0 if none), averaged
  answer_correctness  share of answerable questions whose answer contains every expected fact
  latency             seconds for retrieval + LLM. Model loading and rate-limit waits are excluded
  cost_per_query      US dollars at the paid list price (config.LLM_PRICES), thinking included
"""

import json
from pathlib import Path

import numpy as np

# metric -> (label, format, True when higher is better)
HEADLINE = {
    "recall_at_5": ("Recall@5", "{:.1%}", True),
    "mrr_at_10": ("MRR@10", "{:.3f}", True),
    "answer_correctness": ("Answer correctness", "{:.1%}", True),
    "latency_p50_s": ("Latency p50 (s)", "{:.2f}", False),
    "latency_p95_s": ("Latency p95 (s)", "{:.2f}", False),
    "cost_per_query_usd": ("Cost per query ($)", "{:.6f}", False),
}


def recall(part_ranks: list[int | None]) -> float:
    """Share of the answer's parts that were retrieved."""
    return sum(rank is not None for rank in part_ranks) / len(part_ranks)


def reciprocal_rank(part_ranks: list[int | None]) -> float:
    """1 / rank of the first relevant chunk, 0 when there is none."""
    found = [rank for rank in part_ranks if rank is not None]
    return 1 / min(found) if found else 0.0


def mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def scorecard(records: list[dict]) -> dict:
    """Headline numbers for a run. Latency and cost cover only the replies that were measured."""
    answerable = [r for r in records if r["kind"] != "unanswerable"]
    totals = [r["latency"]["total_s"] for r in records if r["latency"]["total_s"] is not None]
    costs = [r["cost_usd"] for r in records if r["cost_usd"] is not None]
    return {
        "recall_at_5": mean([r["recall_at_5"] for r in answerable]),
        "mrr_at_10": mean([r["reciprocal_rank_at_10"] for r in answerable]),
        "answer_correctness": mean([float(r["correct"]) for r in answerable]),
        "latency_p50_s": float(np.percentile(totals, 50)) if totals else None,
        "latency_p95_s": float(np.percentile(totals, 95)) if totals else None,
        "cost_per_query_usd": mean(costs),
        "measured": f"{len(totals)}/{len(records)}",
    }


def print_scorecard(card: dict, baseline: dict | None = None) -> None:
    def show(template: str, value: float | None) -> str:
        return "-" if value is None else template.format(value)

    print(f"\n{'metric':<22}{'this run':>12}" + (f"{'baseline':>12}  change" if baseline else ""))
    for name, (label, template, higher_is_better) in HEADLINE.items():
        line = f"{label:<22}{show(template, card[name]):>12}"
        if baseline:
            old, new = baseline.get(name), card[name]
            line += f"{show(template, old):>12}"
            if old is not None and new is not None:
                change = new - old
                verdict = "same" if abs(change) < 1e-9 else "better" if (change > 0) == higher_is_better else "worse"
                line += f"  {verdict}" + (f" ({change / old:+.1%})" if old and verdict != "same" else "")
        print(line)
    print(f"(latency and cost measured on {card['measured']} questions)")


def changed_answers(records: list[dict], baseline_answers: list[dict]) -> tuple[list[str], list[str]]:
    """Questions that are (newly passing, newly failing) compared with the baseline."""
    before = {a["question"]: not a["problems"] for a in baseline_answers}
    now = {r["question"]: not r["problems"] for r in records}
    shared = [q for q in now if q in before]
    return [q for q in shared if now[q] and not before[q]], [q for q in shared if before[q] and not now[q]]


def load_baseline(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
