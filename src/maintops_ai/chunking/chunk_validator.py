import json
from pathlib import Path

from maintops_ai.config import PROCESSED_DIR, CHUNKS_DIR
from maintops_ai.chunking.chunker import MAX_CHARS

MIN_CHARS = 30


def validate_chunk_file(chunks_path: Path) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for one chunks file."""
    if not chunks_path.exists():
        return ["missing chunks file"], []

    try:
        lines = chunks_path.read_text(encoding="utf-8").splitlines()
        chunks = [json.loads(line) for line in lines if line.strip()]
    except json.JSONDecodeError:
        return ["chunks file is not valid JSONL"], []

    if not chunks:
        return ["no chunks"], []

    errors, warnings = [], []
    ids = [c.get("chunk_id") for c in chunks]
    if len(ids) != len(set(ids)):
        errors.append("duplicate chunk ids")

    empty = sum(1 for c in chunks if not c.get("text", "").strip())
    no_section = sum(1 for c in chunks if not c.get("section"))
    too_long = sum(1 for c in chunks if len(c.get("text", "")) > MAX_CHARS)
    too_short = sum(1 for c in chunks if 0 < len(c.get("text", "").strip()) < MIN_CHARS)

    if empty:
        errors.append(f"{empty} empty chunks")
    if no_section:
        warnings.append(f"{no_section} chunks without a section heading")
        print(chunks)
    if too_long:
        warnings.append(f"{too_long} chunks over {MAX_CHARS} chars (a single long paragraph or table row)")
    if too_short:
        warnings.append(f"{too_short} chunks under {MIN_CHARS} chars")

    return errors, warnings


def validate_all() -> bool:
    # Every parsed document should have a chunks file
    documents = sorted(PROCESSED_DIR.rglob("*.json"))
    failed = 0

    for json_path in documents:
        relative = json_path.relative_to(PROCESSED_DIR).with_suffix("")
        chunks_path = CHUNKS_DIR / relative.with_suffix(".jsonl")
        errors, warnings = validate_chunk_file(chunks_path)

        if errors:
            failed += 1
            print(f"FAIL {relative}: {', '.join(errors)}")
        else:
            print(f"OK   {relative}")
        for warning in warnings:
            print(f"     warning: {warning}")

    print(f"\n{len(documents) - failed}/{len(documents)} documents have valid chunks.")
    return failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if validate_all() else 1)
