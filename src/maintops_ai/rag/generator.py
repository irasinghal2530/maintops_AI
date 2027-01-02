import hashlib
import re
import time
from pathlib import Path

from google import genai
from google.genai import types

from maintops_ai.config import ANSWER_RETRIEVAL_METHOD, LLM_MODEL
from maintops_ai.llm import JsonlCache, call_metrics, cost_usd, generate
from maintops_ai.rag.chunks import manual_label
from maintops_ai.rag.retriever import TOP_K, Retriever

# The exact sentence the model must use when the chunks don't contain the answer,
# so the validator (and later the UI) can recognise "no answer" reliably.
NOT_FOUND = "I could not find this in the provided manuals."

SYSTEM_PROMPT = f"""You are MaintOps AI, an assistant for motor maintenance technicians.

Answer the question using ONLY the numbered manual excerpts you are given.
- After every sentence that uses an excerpt, cite it with its number in square brackets, e.g. [2] or [1][3].
- Keep values, units, part numbers and safety warnings exactly as they appear in the excerpts.
- Excerpts may come from different manuals. Say which manual a value comes from when more than
  one manual is involved, and never apply one manufacturer's value to another's motors.
- If a procedure has steps, give them as a numbered list.
- Be concise: answer the question, then stop.
- If the excerpts do not contain the answer, reply with exactly: "{NOT_FOUND}"
  Do not answer from general knowledge."""

CITATION = re.compile(r"\[(\d+)\]")


def format_context(chunks: list[dict]) -> str:
    """Number the chunks [1]..[n] and label each with the manual, section and pages it came from."""
    blocks = []
    for n, chunk in enumerate(chunks, start=1):
        pages = ", ".join(str(p) for p in chunk["pages"])
        blocks.append(f"[{n}] {manual_label(chunk)} | {chunk['section']} | pages {pages}\n{chunk['text']}")
    return "\n\n".join(blocks)


class LLMCache(JsonlCache):
    """
    Saved LLM replies, keyed by model + system prompt + prompt. With temperature 0 the same
    prompt gives (nearly) the same reply, so re-running an evaluation reuses earlier replies
    instead of spending the free tier's daily requests. Any change to the model, the system
    prompt or the retrieved chunks changes the key, so stale replies are never reused.
    """

    def __init__(self, path: Path):
        super().__init__(path, field="reply")

    @staticmethod
    def key(prompt: str) -> str:
        return hashlib.sha256(f"{LLM_MODEL}\n{SYSTEM_PROMPT}\n{prompt}".encode("utf-8")).hexdigest()

    def get(self, prompt: str) -> str | None:
        return self.load(self.key(prompt))

    def put(self, prompt: str, reply: str, metrics: dict | None = None) -> None:
        self.store(self.key(prompt), reply, metrics)

    def get_metrics(self, prompt: str) -> dict | None:
        return self.metrics.get(self.key(prompt))


def cited_numbers(answer: str) -> list[int]:
    """Excerpt numbers the answer cites, in order of first appearance."""
    return list(dict.fromkeys(int(n) for n in CITATION.findall(answer)))


class AnswerGenerator:
    def __init__(self, retriever: Retriever | None = None, cache: LLMCache | None = None, measure: bool = False):
        self.retriever = retriever or Retriever()
        self.client = genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment
        self.cache = cache  # optional: the evaluation passes one, interactive use doesn't
        self.measure = measure  # ask again when a saved reply has no recorded time and tokens

    def _ask_llm(self, prompt: str) -> tuple[str, dict | None]:
        """
        Send the prompt to Gemini, or reuse the saved reply when there is one. Also returns the
        call's time and tokens; for a saved reply those of the original call, if recorded.
        """
        if self.cache and (cached := self.cache.get(prompt)) is not None:
            metrics = self.cache.get_metrics(prompt)
            if metrics or not self.measure:
                return cached, metrics
        config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0)
        response, seconds = generate(self.client, prompt, config)
        reply, metrics = (response.text or "").strip(), call_metrics(response, seconds)
        if self.cache and reply:
            self.cache.put(prompt, reply, metrics)
        return reply, metrics

    def answer(self, question: str, source: str | list[str] | None = None, top_k: int = TOP_K) -> dict:
        """Retrieve chunks, ask the LLM to answer from them, and return answer + citations."""
        started = time.perf_counter()
        chunks = self.retriever.search(question, top_k=top_k, source=source, method=ANSWER_RETRIEVAL_METHOD)
        retrieval_s = time.perf_counter() - started
        prompt = f"Manual excerpts:\n\n{format_context(chunks)}\n\nQuestion: {question}"
        text, metrics = self._ask_llm(prompt)
        text = text or "The model returned no answer."

        # Keep only citations that point at a real excerpt
        citations = [
            {"n": n, "manual": manual_label(chunks[n - 1]),
             **{key: chunks[n - 1][key] for key in ("chunk_id", "source", "section", "pages")}}
            for n in cited_numbers(text)
            if 1 <= n <= len(chunks)
        ]

        return {
            "question": question,
            "answer": text,
            "found": NOT_FOUND not in text,
            "citations": citations,
            "chunks": chunks,
            "model": LLM_MODEL,
            "latency": {
                "retrieval_s": round(retrieval_s, 3),
                "llm_s": metrics["seconds"] if metrics else None,
                "total_s": round(retrieval_s + metrics["seconds"], 3) if metrics else None,
            },
            "usage": metrics,
            "cost_usd": cost_usd(metrics) if metrics else None,
        }

    def close(self) -> None:
        self.retriever.close()
