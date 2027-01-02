"""What every Gemini caller shares: retries, the daily-quota error and a reply cache."""

import json
import logging
import time
from pathlib import Path
from typing import Any

import httpx2  # the HTTP client google-genai uses and installs
from google import genai
from google.genai import errors, types

from maintops_ai.config import LLM_MODEL, LLM_PRICES

logger = logging.getLogger(__name__)

# Free-tier keys allow only a few requests per minute: when rate limited or overloaded, wait and retry
RETRIES = 3
RETRY_WAIT_SECONDS = 60
RETRY_CODES = (429, 503)


class DailyQuotaExceeded(Exception):
    """The API key has used up today's requests: retrying within the run won't help."""


def generate(
    client: genai.Client, contents, config: types.GenerateContentConfig
) -> tuple[types.GenerateContentResponse, float]:
    """
    One model call, retried when the API is rate limited or overloaded, or the connection drops.
    Returns the response and the seconds the successful attempt took (waits are not counted).
    """
    attempt = 1
    while True:
        try:
            started = time.perf_counter()
            response = client.models.generate_content(model=LLM_MODEL, contents=contents, config=config)
            return response, time.perf_counter() - started
        except errors.APIError as error:
            if error.code == 429 and "PerDay" in str(error):
                raise DailyQuotaExceeded(str(error)) from error
            if error.code not in RETRY_CODES or attempt == RETRIES:
                raise
            reason = f"API busy ({error.code})"
        except httpx2.TransportError as error:
            if attempt == RETRIES:
                raise
            reason = f"No connection ({error})"
        logger.warning("%s, waiting %ss (attempt %s/%s)", reason, RETRY_WAIT_SECONDS, attempt, RETRIES)
        time.sleep(RETRY_WAIT_SECONDS)
        attempt += 1


def call_metrics(response: types.GenerateContentResponse, seconds: float) -> dict:
    """What one call took: time, tokens, and the model that really answered (Google can reroute)."""
    usage = response.usage_metadata or types.GenerateContentResponseUsageMetadata()
    return {
        "seconds": round(seconds, 3),
        "input_tokens": usage.prompt_token_count or 0,
        "cached_input_tokens": usage.cached_content_token_count or 0,
        "output_tokens": (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
        "served_by": response.model_version,
    }


def cost_usd(metrics: dict) -> float | None:
    """Paid-tier cost of one call, or None when the model has no price in config.LLM_PRICES."""
    price = LLM_PRICES.get(metrics["served_by"]) or LLM_PRICES.get(LLM_MODEL)
    if price is None:
        return None
    fresh_input = metrics["input_tokens"] - metrics["cached_input_tokens"]
    return (fresh_input * price["input"] + metrics["cached_input_tokens"] * price["cached_input"]
            + metrics["output_tokens"] * price["output"]) / 1_000_000


class JsonlCache:
    """Append-only key -> value store, one JSON object per line: {"key", "model", <field>, "metrics"?}."""

    def __init__(self, path: Path, field: str):
        self.path = path
        self.field = field
        self.entries: dict[str, Any] = {}
        self.metrics: dict[str, dict] = {}  # only for entries saved with them
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.entries[entry["key"]] = entry[field]
                    if "metrics" in entry:
                        self.metrics[entry["key"]] = entry["metrics"]

    def load(self, key: str) -> Any | None:
        return self.entries.get(key)

    def store(self, key: str, value: Any, metrics: dict | None = None) -> None:
        self.entries[key] = value
        entry = {"key": key, "model": LLM_MODEL, self.field: value}
        if metrics:
            self.metrics[key] = entry["metrics"] = metrics
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
