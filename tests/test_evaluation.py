"""Tests for the evaluation scoring: no models, vector store or API calls needed."""

import pytest

from maintops_ai.generation import generator
from maintops_ai.generation.answer_validator import (
    check_answer,
    check_unanswerable,
    missing_facts,
    normalize_fact,
)
from maintops_ai.generation.generator import NOT_FOUND, LLMCache, cited_numbers, manual_label
from maintops_ai.retrieval.retrieval_validator import answer_parts, first_correct_rank, normalize


def chunk(text, pages=(1,), source="maint_data"):
    return {"text": text, "pages": list(pages), "source": source}


# --- retrieval: does a chunk hold the answer? ---

def test_normalize_ignores_case_and_extra_whitespace():
    assert normalize("  Stored  INDOORS\n(above -20 °C) ") == "stored indoors (above -20 °c)"


def test_answer_parts_shapes():
    assert answer_parts({"answer_text": "A  b"}) == [["a b"]]
    assert answer_parts({"answer_text": ["A", ["B1", "b2"]]}) == [["a"], ["b1", "b2"]]
    assert answer_parts({"answer_text": ""}) == []
    assert answer_parts({}) == []


def test_answer_text_beats_page_match():
    item = {"expected_pages": [7], "answer_text": "above -20 °C"}
    results = [chunk("right page, wrong text", pages=[7]), chunk("stored indoors (above  -20 °C)", pages=[3])]
    assert first_correct_rank(results, item) == 2


def test_page_check_without_answer_text():
    item = {"expected_pages": [7]}
    assert first_correct_rank([chunk("x", pages=[3]), chunk("y", pages=[7])], item) == 2
    assert first_correct_rank([chunk("x", pages=[3])], item) is None


def test_comparison_needs_every_part_and_ranks_by_the_last():
    item = {"answer_text": ["abb fact", "baldor fact"]}
    results = [chunk("abb fact"), chunk("other"), chunk("baldor fact", source="baldor_mn431")]
    assert first_correct_rank(results, item) == 3
    assert first_correct_rank(results[:2], item) is None


def test_part_with_alternative_wordings():
    item = {"answer_text": [["5 meg ohms", "less than 5 mω"]]}
    assert first_correct_rank([chunk("reading is less than 5 MΩ")], item) == 1


# --- answers: facts, grounding, refusals ---

@pytest.mark.parametrize("written", ["67 000", "67,000", "67000"])
def test_normalize_fact_thousands_separators(written):
    assert normalize_fact(written) == "67000"


def test_normalize_fact_dashes_and_spaces():
    assert normalize_fact("\u221220 °C") == normalize_fact("-20°c")
    assert normalize_fact("25 kg") == "25kg"


@pytest.mark.parametrize("written", ["is 50 $mm^2$", "is 50 mm²", "is $50\\text{ mm}^2$"])
def test_facts_found_through_latex_units(written):
    assert missing_facts(written, {"answer_facts": ["50 mm"]}) == []


def test_missing_facts_with_alternatives():
    item = {"answer_facts": ["67 000", ["half", "½"], "42 000"]}
    assert missing_facts("Duty hours are 67,000 h and ½ of 84 000", item) == ["42 000"]


def answer(text, cited_chunks, found=True):
    return {
        "answer": text,
        "found": found,
        "chunks": cited_chunks,
        "citations": [{"n": n} for n in range(1, len(cited_chunks) + 1)] if found else [],
    }


def test_check_answer_grounded_and_correct():
    item = {"answer_text": "above -20 °C", "answer_facts": ["-20"]}
    check = check_answer(answer("Store above -20 °C [1].", [chunk("stored indoors (above -20 °C)")]), item)
    assert check == {"grounded": True, "correct": True, "problems": []}


def test_check_answer_cites_wrong_chunk_and_misses_fact():
    item = {"answer_text": "above -20 °C", "answer_facts": ["-20"]}
    check = check_answer(answer("Store it somewhere dry [1].", [chunk("dry conditions")]), item)
    assert not check["grounded"] and not check["correct"]
    assert len(check["problems"]) == 2


def test_check_answer_not_found_is_neither_grounded_nor_correct():
    check = check_answer(answer(NOT_FOUND, [], found=False), {"answer_text": "x", "answer_facts": []})
    assert check["grounded"] is False and check["correct"] is False


def test_check_unanswerable():
    assert check_unanswerable(answer(NOT_FOUND, [], found=False))["refused"]
    assert not check_unanswerable(answer("It is 60 % [1].", [chunk("x")]))["refused"]


def test_search_each_interleaves_manuals_by_rank():
    from maintops_ai.retrieval.retriever import Retriever

    retriever = Retriever.__new__(Retriever)  # skip loading models and the vector store
    hits = {"abb": ["a1", "a2", "a3"], "baldor": ["b1"]}
    retriever.search = lambda query, top_k, source, method: hits[source][:top_k]
    assert Retriever._search_each(retriever, "q", 3, ["abb", "baldor"], "hybrid") == ["a1", "b1", "a2", "a3"]


# --- generator helpers ---

def test_cited_numbers_in_order_without_duplicates():
    assert cited_numbers("A [2]. B [1][2]. C [3]") == [2, 1, 3]


def test_manual_label():
    assert manual_label({"source": "x", "manufacturer": "ABB", "document_code": "D-1", "revision": "Rev H"}) == "ABB D-1 (Rev H)"
    assert manual_label({"source": "old_manual"}) == "old_manual"


def test_llm_cache_round_trip_and_key_changes_with_prompt(tmp_path, monkeypatch):
    cache = LLMCache(tmp_path / "cache.jsonl")
    cache.put("prompt one", "reply one")
    reloaded = LLMCache(tmp_path / "cache.jsonl")
    assert reloaded.get("prompt one") == "reply one"
    assert reloaded.get("prompt two") is None
    # A different system prompt must not reuse old replies
    monkeypatch.setattr(generator, "SYSTEM_PROMPT", "something else")
    assert reloaded.get("prompt one") is None
