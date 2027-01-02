"""The search_manuals tool: the bridge from the agent to RAG. Looks up which manual applies, then searches it."""

from contextlib import closing
from typing import Literal

from pydantic import BaseModel, Field

from maintops_ai.config import ANSWER_RETRIEVAL_METHOD, MANUALS
from maintops_ai.equipment.database import connect_read_only
from maintops_ai.rag.chunks import manual_label
from maintops_ai.tools.registry import load_equipment, unknown_motor
from maintops_ai.tools.schemas import MOTOR_ID_PATTERN

MANUAL_RESULTS = 5
EXCERPT_CHARS = 1500


class SearchManuals(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    motor_id: str | None = Field(None, pattern=MOTOR_ID_PATTERN, description="Optional: search only the manual for this motor")
    manual: Literal[tuple(MANUALS)] | None = Field(None, description="Optional: search only this manual")


class ManualSearch:
    """search_manuals needs the retriever (embedding models + Qdrant): loaded on first use only."""

    def __init__(self):
        self.retriever = None

    def __call__(self, args: SearchManuals) -> dict:
        source = args.manual
        if args.motor_id:
            with closing(connect_read_only()) as conn:
                eq = load_equipment(conn, args.motor_id)
                if eq is None:
                    return unknown_motor(conn, args.motor_id)
            source = eq["manual_source"]
        if self.retriever is None:
            from maintops_ai.rag.retriever import Retriever
            self.retriever = Retriever()
        chunks = self.retriever.search(args.question, top_k=MANUAL_RESULTS, source=source,
                                       method=ANSWER_RETRIEVAL_METHOD)
        return {"excerpts": [
            {"manual": manual_label(c), "section": c["section"], "pages": c["pages"],
             "text": c["text"][:EXCERPT_CHARS]}
            for c in chunks
        ]}

    def close(self):
        if self.retriever:
            self.retriever.close()
