import json
import re
from pathlib import Path

from docling.chunking import HierarchicalChunker
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer
from docling_core.types.doc import DoclingDocument, TableItem

from maintops_ai.config import CHUNKS_DIR, MANUALS, PROCESSED_DIR

# Pieces of the same section are merged until a chunk would pass this size.
# Larger tables are split into row groups; a single long paragraph is kept whole.
MAX_CHARS = 1500


class MarkdownTables(ChunkingSerializerProvider):
    """Write tables as markdown (one row per line) instead of one long sentence."""

    def get_serializer(self, doc):
        return ChunkingDocSerializer(doc=doc, table_serializer=MarkdownTableSerializer())


def _compact_table(text: str) -> str:
    """Drop the column padding markdown tables add: '| a      |' -> '| a |'."""
    text = re.sub(r" {2,}", " ", text)
    return re.sub(r"-{3,}", "---", text)


def _split_table(text: str) -> list[str]:
    """Split a large markdown table into row groups, repeating caption and header in each."""
    lines = text.splitlines()
    first_row = next((i for i, line in enumerate(lines) if line.startswith("|")), 0)
    header, rows = lines[: first_row + 2], lines[first_row + 2 :]
    header_size = sum(len(line) + 1 for line in header)

    groups, current, size = [], [], header_size
    for row in rows:
        if current and size + len(row) + 1 > MAX_CHARS:
            groups.append("\n".join(header + current))
            current, size = [], header_size
        current.append(row)
        size += len(row) + 1
    if current:
        groups.append("\n".join(header + current))
    return groups


def _piece_texts(piece) -> list[str]:
    """Text of one chunker piece, with tables compacted and split if needed."""
    text = piece.text.strip()
    if any(isinstance(item, TableItem) for item in piece.meta.doc_items):
        text = _compact_table(text)
        if len(text) > MAX_CHARS:
            return _split_table(text)
    return [text]


def manual_info(source: str) -> dict:
    """Manufacturer, document code and revision for a manual, from config.MANUALS."""
    info = MANUALS.get(source)
    if info is None:
        print(f"  Warning: '{source}' is not in config.MANUALS; its chunks get no manufacturer or revision")
        info = {}
    return {key: info.get(key, "") for key in ("manufacturer", "document_code", "revision")}


def chunk_document(document: DoclingDocument, source: str) -> list[dict]:
    """Split a parsed document into section-aware chunks."""
    chunks = []
    current = None
    info = manual_info(source)

    # HierarchicalChunker gives one piece per paragraph, list or table,
    # along with the headings it sits under
    for piece in HierarchicalChunker(serializer_provider=MarkdownTables()).chunk(document):
        headings = piece.meta.headings or []
        pages = {prov.page_no for item in piece.meta.doc_items for prov in item.prov}

        for text in _piece_texts(piece):
            # Skip decorative leftovers such as a lone "-"
            if not any(ch.isalnum() for ch in text):
                continue

            same_section = current is not None and current["headings"] == headings
            fits = current is not None and len(current["text"]) + len(text) + 2 <= MAX_CHARS

            if same_section and fits:
                current["text"] += "\n\n" + text
                current["pages"] = sorted(set(current["pages"]) | pages)
            else:
                current = {
                    "chunk_id": f"{source}#{len(chunks):04d}",
                    "source": source,
                    **info,
                    "section": headings[-1] if headings else "",
                    "headings": headings,
                    "pages": sorted(pages),
                    "text": text,
                }
                chunks.append(current)

    return chunks


def chunk_all(processed_dir: Path = PROCESSED_DIR, chunks_dir: Path = CHUNKS_DIR) -> None:
    json_files = sorted(processed_dir.rglob("*.json"))

    if not json_files:
        print(f"No parsed documents found in {processed_dir}")
        return

    for json_path in json_files:
        relative = json_path.relative_to(processed_dir).with_suffix("")
        document = DoclingDocument.load_from_json(json_path)
        chunks = chunk_document(document, source=relative.as_posix())

        # One JSON object per line, mirroring the processed folder layout
        output_path = chunks_dir / relative.with_suffix(".jsonl")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        print(f"{relative}: {len(chunks)} chunks")


if __name__ == "__main__":
    chunk_all()
