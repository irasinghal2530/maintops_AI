"""Helpers for reading and describing chunks, free of model and vector-store imports."""

import json
from pathlib import Path


def load_chunks(chunks_path: Path) -> list[dict]:
    with chunks_path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def embedding_text(chunk: dict) -> str:
    """Text that gets embedded: the section heading gives the chunk its context."""
    return f"{chunk['section']}\n\n{chunk['text']}" if chunk["section"] else chunk["text"]


def manual_label(chunk: dict) -> str:
    """e.g. 'ABB 3GZF500730-85 (Rev H, 06-2022)'; falls back to the source id for unlabelled manuals."""
    if not chunk.get("manufacturer"):
        return chunk["source"]
    return f"{chunk['manufacturer']} {chunk['document_code']} ({chunk['revision']})"
