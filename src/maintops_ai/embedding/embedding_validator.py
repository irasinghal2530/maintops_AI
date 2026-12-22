import json
import math

from qdrant_client import QdrantClient, models

from maintops_ai.config import CHUNKS_DIR, COLLECTION_NAME, VECTOR_DB_DIR


def stored_points(client: QdrantClient, source: str) -> list:
    """All stored points (with vectors) for one manual."""
    points, offset = [], None
    while True:
        batch, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
            ),
            with_vectors=True,
            limit=256,
            offset=offset,
        )
        points.extend(batch)
        if offset is None:
            return points


def validate_source(client: QdrantClient, chunk_ids: set[str], source: str, vector_size: int) -> list[str]:
    """Return a list of problems for one manual (empty if fine)."""
    points = stored_points(client, source)
    stored_ids = {p.payload.get("chunk_id") for p in points}
    problems = []

    missing = chunk_ids - stored_ids
    extra = stored_ids - chunk_ids
    if missing:
        problems.append(f"{len(missing)} chunks not stored")
    if extra:
        problems.append(f"{len(extra)} stored chunks no longer in the chunks file")

    for point in points:
        vector = point.vector["dense"]
        if len(vector) != vector_size:
            problems.append(f"{point.payload.get('chunk_id')}: vector has {len(vector)} dimensions")
            break
        norm = math.sqrt(sum(x * x for x in vector))
        if not math.isfinite(norm) or abs(norm - 1) > 0.01:
            problems.append(f"{point.payload.get('chunk_id')}: vector is not normalized")
            break
        sparse = point.vector.get("sparse")
        if sparse is None or not sparse.indices:
            problems.append(f"{point.payload.get('chunk_id')}: no sparse (keyword) vector")
            break
        if not point.payload.get("text"):
            problems.append(f"{point.payload.get('chunk_id')}: no text in payload")
            break

    return problems


def validate_all() -> bool:
    client = QdrantClient(path=str(VECTOR_DB_DIR))
    try:
        if not client.collection_exists(COLLECTION_NAME):
            print(f"FAIL collection '{COLLECTION_NAME}' does not exist")
            return False

        vector_size = client.get_collection(COLLECTION_NAME).config.params.vectors["dense"].size
        chunk_files = sorted(CHUNKS_DIR.rglob("*.jsonl"))
        failed = 0

        # Every chunks file should be fully and correctly stored
        for chunks_path in chunk_files:
            with chunks_path.open(encoding="utf-8") as f:
                chunks = [json.loads(line) for line in f if line.strip()]
            if not chunks:
                continue

            source = chunks[0]["source"]
            problems = validate_source(client, {c["chunk_id"] for c in chunks}, source, vector_size)
            if problems:
                failed += 1
                print(f"FAIL {source}: {', '.join(problems)}")
            else:
                print(f"OK   {source}: {len(chunks)} chunks stored")

        print(f"\n{len(chunk_files) - failed}/{len(chunk_files)} manuals correctly embedded.")
        return failed == 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(0 if validate_all() else 1)
