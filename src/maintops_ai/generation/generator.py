import re
import sys
import time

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
- If a procedure has steps, give them as a numbered list.
- Be concise: answer the question, then stop.
- If the excerpts do not contain the answer, reply with exactly: "{NOT_FOUND}"
  Do not answer from general knowledge."""

CITATION = re.compile(r"\[(\d+)\]")

# Free-tier keys allow only a few requests per minute: on "429 too many requests", wait and retry
RETRIES = 3
RETRY_WAIT_SECONDS = 60


def format_context(chunks: list[dict]) -> str:
    """Number the chunks [1]..[n] and label each with where it came from."""
    blocks = []
    for n, chunk in enumerate(chunks, start=1):
        pages = ", ".join(str(p) for p in chunk["pages"])
        blocks.append(f"[{n}] {chunk['source']} | {chunk['section']} | pages {pages}\n{chunk['text']}")
    return "\n\n".join(blocks)


def cited_numbers(answer: str) -> list[int]:
    """Excerpt numbers the answer cites, in order of first appearance."""
    return list(dict.fromkeys(int(n) for n in CITATION.findall(answer)))


class AnswerGenerator:
    def __init__(self, retriever: Retriever | None = None):
        self.retriever = retriever or Retriever()
        self.client = genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment

    def _ask_llm(self, prompt: str) -> str:
        """Send the prompt to Gemini, retrying when the free-tier rate limit is hit."""
        config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0)
        for attempt in range(1, RETRIES + 1):
            try:
                response = self.client.models.generate_content(model=LLM_MODEL, contents=prompt, config=config)
                return (response.text or "").strip()
            except errors.APIError as error:
                if error.code != 429 or attempt == RETRIES:
                    raise
                print(f"  rate limit hit, waiting {RETRY_WAIT_SECONDS}s (attempt {attempt}/{RETRIES})")
                time.sleep(RETRY_WAIT_SECONDS)

    def answer(self, question: str, source: str | None = None, top_k: int = TOP_K) -> dict:
        """Retrieve chunks, ask the LLM to answer from them, and return answer + citations."""
        chunks = self.retriever.search(question, top_k=top_k, source=source, method=ANSWER_RETRIEVAL_METHOD)
        prompt = f"Manual excerpts:\n\n{format_context(chunks)}\n\nQuestion: {question}"
        text = self._ask_llm(prompt) or "The model returned no answer."

        # Keep only citations that point at a real excerpt
        citations = [
            {"n": n, **{key: chunks[n - 1][key] for key in ("chunk_id", "source", "section", "pages")}}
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
        print(f"  [{c['n']}] {c['source']} | {c['section']} | pages {c['pages']}")
    generator.close()
