from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]

# Load API keys (e.g. GEMINI_API_KEY) from maintops-ai/.env into the environment
load_dotenv(ROOT_DIR / ".env")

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

# Cross-encoder that re-scores the top hybrid candidates by reading question and chunk together.
# Small and fast on CPU (BAAI/bge-reranker-base took ~28 s per question here, this ~2-5 s).
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Hosted LLM (Gemini API, free tier) that writes the final answer from the retrieved chunks.
# Any model your key can use works here; see the list in Google AI Studio.
LLM_MODEL = "gemini-2.5-flash"

# Retrieval method that feeds the LLM (hybrid found 50/50 answers in the top 5)
ANSWER_RETRIEVAL_METHOD = "hybrid"

# Evaluation folder (questions in, results out)
EVAL_DIR = DATA_DIR / "eval"

# Hand-checked questions used to measure retrieval quality
QUESTIONS_FILE = EVAL_DIR / "retrieval_questions_expanded.json"
