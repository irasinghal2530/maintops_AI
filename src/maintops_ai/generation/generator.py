import hashlib
import json
import re
import sys
import time
from pathlib import Path

from google import genai
from google.genai import errors, types

from maintops_ai.config import ANSWER_RETRIEVAL_METHOD, LLM_MODEL
from maintops_ai.retrieval.retriever import TOP_K, Retriever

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

# Free-tier keys allow only a few requests per minute: on "429 too many requests", wait and retry
RETRIES = 3
RETRY_WAIT_SECONDS = 60


def manual_label(chunk: dict) -> str:
    """e.g. 'ABB 3GZF500730-85 (Rev H, 06-2022)'; falls back to the source id for unlabelled manuals."""
    if not chunk.get("manufacturer"):
        return chunk["source"]
    return f"{chunk['manufacturer']} {chunk['document_code']} ({chunk['revision']})"


def format_context(chunks: list[dict]) -> str:
    """Number the chunks [1]..[n] and label each with the manual, section and pages it came from."""
    blocks = []
    for n, chunk in enumerate(chunks, start=1):
        pages = ", ".join(str(p) for p in chunk["pages"])
        blocks.append(f"[{n}] {manual_label(chunk)} | {chunk['section']} | pages {pages}\n{chunk['text']}")
    return "\n\n".join(blocks)


class DailyQuotaExceeded(Exception):
    """The API key has used up today's requests: retrying within the run won't help."""


class LLMCache:
    """
    Saved LLM replies, keyed by model + system prompt + prompt. With temperature 0 the same
    prompt gives (nearly) the same reply, so re-running an evaluation reuses earlier replies
    instead of spending the free tier's daily requests. Any change to the model, the system
    prompt or the retrieved chunks changes the key, so stale replies are never reused.
    """

    def __init__(self, path: Path):
        self.path = path
        self.replies = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.replies[entry["key"]] = entry["reply"]

    @staticmethod
    def key(prompt: str) -> str:
        return hashlib.sha256(f"{LLM_MODEL}\n{SYSTEM_PROMPT}\n{prompt}".encode("utf-8")).hexdigest()

    def get(self, prompt: str) -> str | None:
        return self.replies.get(self.key(prompt))

    def put(self, prompt: str, reply: str) -> None:
        key = self.key(prompt)
        self.replies[key] = reply
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "model": LLM_MODEL, "reply": reply}, ensure_ascii=False) + "\n")


def cited_numbers(answer: str) -> list[int]:
    """Excerpt numbers the answer cites, in order of first appearance."""
    return list(dict.fromkeys(int(n) for n in CITATION.findall(answer)))


class AnswerGenerator:
    def __init__(self, retriever: Retriever | None = None, cache: LLMCache | None = None):
        self.retriever = retriever or Retriever()
        self.client = genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment
        self.cache = cache  # optional: the evaluation passes one, interactive use doesn't

    def _ask_llm(self, prompt: str) -> str:
        """Send the prompt to Gemini, retrying when the per-minute rate limit is hit."""
        if self.cache and (cached := self.cache.get(prompt)) is not None:
            return cached

        config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0)
        for attempt in range(1, RETRIES + 1):
            try:
                response = self.client.models.generate_content(model=LLM_MODEL, contents=prompt, config=config)
                reply = (response.text or "").strip()
                if self.cache and reply:
                    self.cache.put(prompt, reply)
                return reply
            except errors.APIError as error:
                if error.code == 429 and "PerDay" in str(error):
                    raise DailyQuotaExceeded(str(error)) from error
                if error.code != 429 or attempt == RETRIES:
                    raise
                print(f"  rate limit hit, waiting {RETRY_WAIT_SECONDS}s (attempt {attempt}/{RETRIES})")
                time.sleep(RETRY_WAIT_SECONDS)

    def answer(self, question: str, source: str | list[str] | None = None, top_k: int = TOP_K) -> dict:
        """Retrieve chunks, ask the LLM to answer from them, and return answer + citations."""
        chunks = self.retriever.search(question, top_k=top_k, source=source, method=ANSWER_RETRIEVAL_METHOD)
        prompt = f"Manual excerpts:\n\n{format_context(chunks)}\n\nQuestion: {question}"
        text = self._ask_llm(prompt) or "The model returned no answer."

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
        }

    def close(self) -> None:
        self.retriever.close()


if __name__ == "__main__":
    # Usage: python -m maintops_ai.generation.generator "your question"
    question = " ".join(sys.argv[1:]) or "What should I do if the motor fails to start?"

    generator = AnswerGenerator()
    result = generator.answer(question)
    print(f"Q: {question}\n\n{result['answer']}\n\nSources:")
    for c in result["citations"]:
        print(f"  [{c['n']}] {c['manual']} | {c['section']} | pages {c['pages']}")
    generator.close()
