from retrieval.vector_store import ChromaVectorStore
from retrieval.hybrid_retriever import HybridRetriever
# 1. Connect to the already-persisted ChromaDB (no re-indexing)
vector_store = ChromaVectorStore(
    persist_directory="data/chroma_db",
    collection_name="northbridge_documents",
)
# 2. Load the BM25 corpus from the saved pickle file (loads in ~0.01s)
hybrid = HybridRetriever.load_corpus(
    vector_store=vector_store,
    filepath="data/bm25_corpus.pkl",
    weights=[0.5, 0.5],
    default_top_k=4,
)
# 3. Query immediately with or without status filtering
results = hybrid.search(
    query="What is the Business Plus monthly fee?",
    status_filter="current",  # or "superseded" or None
    top_k=3,
)

print(results)

