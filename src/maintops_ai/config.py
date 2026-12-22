from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"

RAW_DIR = DATA_DIR / "raw" / "manuals"

PROCESSED_DIR = DATA_DIR / "processed" / "manuals"

CHUNKS_DIR = DATA_DIR / "chunks" / "manuals"

# Vector store (Qdrant in local mode: saved in a folder, no server needed)
VECTOR_DB_DIR = DATA_DIR / "vector_db"
COLLECTION_NAME = "manuals"

# Small, strong English embedding model (384 dimensions)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# BGE models expect this in front of search queries (not in front of stored chunks)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Keyword (sparse) model: BM25 word weights; Qdrant adds the IDF part at search time
SPARSE_MODEL = "Qdrant/bm25"

# Evaluation folder (questions in, results out)
EVAL_DIR = DATA_DIR / "eval"

# Hand-checked questions used to measure retrieval quality
QUESTIONS_FILE = EVAL_DIR / "retrieval_questions_expanded.json"
