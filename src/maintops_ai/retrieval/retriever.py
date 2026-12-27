import sys

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

from maintops_ai.config import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    QUERY_PREFIX,
    RERANKER_MODEL,
    SPARSE_MODEL,
    VECTOR_DB_DIR,
)
from maintops_ai.embedding.embedder import embedding_text

TOP_K = 5
METHODS = ("dense", "sparse", "hybrid", "hybrid_rerank")

# Reranking: hybrid search fetches this many candidates, the cross-encoder re-scores them
RERANK_CANDIDATES = 20

# Hybrid: each method first fetches this many candidates, then RRF merges the two lists
HYBRID_CANDIDATES = 20
# RRF constant: score = sum of 1 / (RRF_K + rank). Smaller k gives first places more weight.
# The common k=60 is tuned for large collections. With few chunks, most appear in both
# candidate lists, and k=60 let any chunk found by both beat one ranked 1st by a single
# method. On the 50 evaluation questions: k=60 found 48/50, k=2 found 50/50 with higher MRR.
# k=2 is also Qdrant's default.
RRF_K = 2


class Retriever:
    """
    Finds the chunks that best match a question.
      dense  - by meaning: finds "won't turn" when the manual says "fails to start"
      sparse - by keywords (BM25): finds exact terms like "M3AA", "2006/42/EC", "Pt100"
      hybrid - runs both and merges their rankings with reciprocal rank fusion (RRF)
      hybrid_rerank - hybrid candidates, re-ordered by a cross-encoder
    """

    def __init__(self):
        # Loaded once and reused for every search
        self.dense_model = SentenceTransformer(EMBEDDING_MODEL)
        self.sparse_model = SparseTextEmbedding(SPARSE_MODEL)
        self.client = QdrantClient(path=str(VECTOR_DB_DIR))
        self._reranker = None  # loaded on first use, so other methods don't pay for it

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(RERANKER_MODEL)
        return self._reranker

    def _query_vector(self, query: str, method: str):
        if method == "dense":
            return self.dense_model.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
        if method == "sparse":
            sparse = next(iter(self.sparse_model.query_embed(query)))
            return models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist())
        raise ValueError(f"method must be one of {METHODS}, got '{method}'")

    def search(
        self,
        query: str,
        top_k: int = TOP_K,
        source: str | list[str] | None = None,
        method: str = "dense",
    ) -> list[dict]:
        """
        Return the top_k chunks for a question, best first.
        method: "dense" (meaning), "sparse" (keywords), "hybrid" (both, merged)
                or "hybrid_rerank" (hybrid, then re-ordered by a cross-encoder).
        source: e.g. "maint_data" to search only one manual, or a list of manuals
                to compare: each is searched on its own (top_k chunks each).
        """
        if isinstance(source, list):
            return self._search_each(query, top_k, source, method)

        if method == "hybrid_rerank":
            candidates = self.search(query, top_k=RERANK_CANDIDATES, source=source, method="hybrid")
            return self._rerank(query, candidates, top_k)

        search_filter = None
        if source:
            search_filter = models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
            )

        if method == "hybrid":
            hits = self._hybrid_search(query, top_k, search_filter)
        else:
            hits = self.client.query_points(
                collection_name=COLLECTION_NAME,
                query=self._query_vector(query, method),
                using=method,  # the named vector to search: "dense" or "sparse"
                query_filter=search_filter,
                limit=top_k,
            ).points

        # Each result: the stored chunk (text, section, pages, ...) plus its score.
        # Dense: cosine similarity (0-1). Sparse: BM25 (no fixed range). Hybrid: RRF score.
        # Hybrid_rerank: cross-encoder relevance (higher = better, can be negative).
        return [{**hit.payload, "score": hit.score} for hit in hits]

    def _search_each(self, query: str, top_k: int, sources: list[str], method: str) -> list[dict]:
        """
        Search each manual separately and interleave the results by rank
        (1st of each manual, then 2nd of each, ...).
        Searching them together lets one manual fill the whole top_k: on the comparison
        questions the cover pages of both manuals, which match "ABB" and "Baldor",
        pushed one manual's answer out of the top 5.
        """
        per_source = [self.search(query, top_k=top_k, source=s, method=method) for s in sources]
        return [hits[i] for i in range(top_k) for hits in per_source if i < len(hits)]

    def _hybrid_search(self, query: str, top_k: int, search_filter):
        """
        Dense and sparse scores are on different scales, so they can't be added.
        RRF uses only each chunk's rank in each list:
            score = 1 / (RRF_K + dense_rank) + 1 / (RRF_K + sparse_rank)
        A chunk ranked well by both rises to the top; one found by only one still counts.
        Qdrant runs both searches (prefetch) and the fusion in a single query.
        """
        return self.client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=self._query_vector(query, "dense"),
                    using="dense",
                    filter=search_filter,
                    limit=HYBRID_CANDIDATES,
                ),
                models.Prefetch(
                    query=self._query_vector(query, "sparse"),
                    using="sparse",
                    filter=search_filter,
                    limit=HYBRID_CANDIDATES,
                ),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=RRF_K)),
            limit=top_k,
        ).points

    def _rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        """
        Dense and sparse search compare vectors made separately for the question and
        each chunk. A cross-encoder reads the question and a chunk together and scores
        how well the chunk answers it: more accurate, but too slow to run on every
        chunk, so it only re-scores the hybrid candidates.
        """
        if not candidates:
            return []
        # Same text the chunk was embedded with: section heading + chunk text
        pairs = [(query, embedding_text(chunk)) for chunk in candidates]
        scores = self.reranker.predict(pairs)

        reranked = [{**chunk, "score": float(score)} for chunk, score in zip(candidates, scores)]
        reranked.sort(key=lambda chunk: chunk["score"], reverse=True)
        return reranked[:top_k]

    def close(self) -> None:
        self.client.close()


if __name__ == "__main__":
    # Usage: python -m maintops_ai.retrieval.retriever "your question"
    # Shows every method's results one after the other, for comparison.
    question = " ".join(sys.argv[1:]) or "What should I do if the motor fails to start?"

    retriever = Retriever()
    print(f"Q: {question}")
    for method in METHODS:
        print(f"\n=== {method.upper()} ===")
        for rank, result in enumerate(retriever.search(question, method=method), start=1):
            print(f"{rank}. [{result['score']:.3f}] {result['section']} | pages {result['pages']}")
            print(f"   {result['text'][:160].replace(chr(10), ' ')}")
    retriever.close()
