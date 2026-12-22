import json
import uuid
from pathlib import Path

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from maintops_ai.config import (
    CHUNKS_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    SPARSE_MODEL,
    VECTOR_DB_DIR,
)

BATCH_SIZE = 32


def load_chunks(chunks_path: Path) -> list[dict]:
    with chunks_path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def embedding_text(chunk: dict) -> str:
    """Text that gets embedded: the section heading gives the chunk its context."""
    return f"{chunk['section']}\n\n{chunk['text']}" if chunk["section"] else chunk["text"]


def create_collection(client: QdrantClient, vector_size: int) -> None:
    """
    Each chunk is stored with two vectors:
      dense  - meaning of the text (similar meaning = close vectors)
      sparse - BM25 keyword weights (shared exact words = match)
    """
    if client.collection_exists(COLLECTION_NAME):
        sparse_config = client.get_collection(COLLECTION_NAME).config.params.sparse_vectors or {}
        if "sparse" in sparse_config:
            return
        # Collection from before sparse vectors were added: rebuild it
        print(f"Recreating collection '{COLLECTION_NAME}' to add sparse vectors")
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={"dense": models.VectorParams(size=vector_size, distance=models.Distance.COSINE)},
        # IDF: words that are rare across all chunks count more than common ones
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )


def store_chunks(
    client: QdrantClient,
    dense_model: SentenceTransformer,
    sparse_model: SparseTextEmbedding,
    chunks: list[dict],
) -> None:
    source = chunks[0]["source"]

    # Remove this manual's old chunks first, so re-running never leaves stale ones behind
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.Filter(
            must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
        ),
    )

    texts = [embedding_text(chunk) for chunk in chunks]
    dense_vectors = dense_model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    sparse_vectors = list(sparse_model.embed(texts, batch_size=BATCH_SIZE))

    points = [
        models.PointStruct(
            # Same chunk_id always gives the same point id
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["chunk_id"])),
            vector={
                "dense": dense.tolist(),
                "sparse": models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
            },
            payload=chunk,  # chunk_id, source, section, headings, pages, text
        )
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)


def embed_all(chunks_dir: Path = CHUNKS_DIR) -> None:
    chunk_files = sorted(chunks_dir.rglob("*.jsonl"))
    if not chunk_files:
        print(f"No chunk files found in {chunks_dir}")
        return

    dense_model = SentenceTransformer(EMBEDDING_MODEL)
    sparse_model = SparseTextEmbedding(SPARSE_MODEL)
    client = QdrantClient(path=str(VECTOR_DB_DIR))
    create_collection(client, dense_model.get_embedding_dimension())

    for chunks_path in chunk_files:
        chunks = load_chunks(chunks_path)
        if chunks:
            store_chunks(client, dense_model, sparse_model, chunks)
            print(f"{chunks_path.relative_to(chunks_dir)}: stored {len(chunks)} chunks")

    total = client.count(collection_name=COLLECTION_NAME).count
    print(f"Collection '{COLLECTION_NAME}' now holds {total} chunks.")
    client.close()


if __name__ == "__main__":
    embed_all()
