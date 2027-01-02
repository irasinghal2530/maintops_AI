"""RAG metrics: recall@5, MRR@10, latency, cost and the baseline comparison. No models or API calls."""

import pytest
from google.genai import types

from maintops_ai import llm
from maintops_ai.evaluation.metrics import changed_answers, print_scorecard, reciprocal_rank, recall, scorecard
from maintops_ai.evaluation.retrieval import retrieval_metrics
from maintops_ai.rag.generator import AnswerGenerator, LLMCache


class FakeRetriever:
    def __init__(self, texts):
        self.texts = texts

    def search(self, question, top_k, source, method):
        size = top_k * (len(source) if isinstance(source, list) else 1)
        return [{"text": t, "pages": [1]} for t in self.texts[:size]]


def test_recall_gives_partial_credit_and_mrr_uses_the_first_relevant():
    assert recall([None, 4]) == 0.5
    assert reciprocal_rank([None, 4]) == 0.25
    assert reciprocal_rank([2, 4]) == 0.5
    assert reciprocal_rank([None]) == 0


def test_rank_7_counts_for_mrr_at_10_but_not_recall_at_5():
    retriever = FakeRetriever(["x"] * 6 + ["the fact"] + ["x"] * 5)
    context, metrics = retrieval_metrics(retriever, {"question": "q", "answer_text": "the fact", "source": "m"}, "hybrid")
    assert len(context) == 5
    assert metrics == {"recall_at_5": 0, "reciprocal_rank_at_10": pytest.approx(1 / 7)}


def test_comparison_context_is_top_5_of_each_manual():
    item = {"question": "q", "answer_text": ["fact a", "fact b"], "source": ["m1", "m2"]}
    context, metrics = retrieval_metrics(FakeRetriever(["x", "fact a"] + ["x"] * 18), item, "hybrid")
    assert len(context) == 10
    assert metrics == {"recall_at_5": 0.5, "reciprocal_rank_at_10": 0.5}


def response():
    return types.GenerateContentResponse(
        model_version="gemini-3.5-flash-lite",
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text="new reply")]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1000, cached_content_token_count=200, candidates_token_count=60, thoughts_token_count=40))


def test_cost_counts_thinking_and_discounts_cached_input():
    metrics = llm.call_metrics(response(), 1.23456)
    assert metrics["output_tokens"] == 100 and metrics["seconds"] == 1.235
    assert llm.cost_usd(metrics) == pytest.approx((800 * 0.30 + 200 * 0.03 + 100 * 2.50) / 1e6)


@pytest.mark.parametrize("failure", [
    llm.errors.APIError(429, {"error": {"message": "per minute"}}),
    llm.httpx2.ConnectError("getaddrinfo failed"),
])
def test_retries_without_counting_the_wait_as_latency(monkeypatch, failure):
    clock, attempts = [0.0], []
    monkeypatch.setattr(llm.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(llm.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    class Models:
        def generate_content(self, **_):
            attempts.append(1)
            clock[0] += 2
            if len(attempts) == 1:
                raise failure
            return response()

    _, seconds = llm.generate(type("Client", (), {"models": Models()})(), "prompt", None)
    assert len(attempts) == 2 and seconds == 2


def test_measure_re_asks_only_replies_without_metrics(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("maintops_ai.rag.generator.generate", lambda *a: calls.append(1) or (response(), 1.0))
    cache = LLMCache(tmp_path / "cache.jsonl")
    cache.put("p", "old reply")
    generator = AnswerGenerator.__new__(AnswerGenerator)
    generator.client, generator.cache, generator.measure = None, cache, False
    assert generator._ask_llm("p") == ("old reply", None) and not calls
    generator.measure = True
    assert generator._ask_llm("p")[0] == "new reply"
    generator.cache = LLMCache(tmp_path / "cache.jsonl")  # reloaded from disk: the measured reply wins
    reply, metrics = generator._ask_llm("p")
    assert reply == "new reply" and metrics["seconds"] == 1.0 and len(calls) == 1


def record(question, correct=True, total=1.0, kind="single"):
    return {"question": question, "kind": kind, "correct": correct, "problems": [] if correct else ["wrong"],
            "recall_at_5": 1.0, "reciprocal_rank_at_10": 0.5, "latency": {"total_s": total}, "cost_usd": total and 0.001}


def test_scorecard_and_comparison(capsys):
    card = scorecard([record("a"), record("b", correct=False, total=3.0), record("c", total=None)])
    assert card["answer_correctness"] == pytest.approx(2 / 3)
    assert card["latency_p50_s"] == 2.0 and card["measured"] == "2/3"
    print_scorecard({**card, "latency_p50_s": 1.0, "mrr_at_10": 0.4}, card)
    out = capsys.readouterr().out
    assert "better (-50.0%)" in out and "worse (-20.0%)" in out


def test_changed_answers():
    before = [{"question": "a", "problems": []}, {"question": "b", "problems": ["x"]}]
    assert changed_answers([record("a", correct=False), record("b")], before) == (["b"], ["a"])
