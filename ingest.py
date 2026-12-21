"""
Entry-point script:
1. Parses the two raw PDF files via Docling into page-level Documents with exact metadata.
2. Chunks documents via Markdown-aware recursive text splitter.
3. Persists vectors to local SQLite ChromaDB with Google Generative AI Embeddings.
4. Persists the BM25 chunk corpus to disk.
5. Verifies hybrid retrieval on test queries.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Ensure root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT / "app" / ".env")

from ingestion.pdf_processor import load_and_process_pdfs
from ingestion.chunker import chunk_documents
from retrieval.vector_store import ChromaVectorStore, get_embedding_model
from retrieval.hybrid_retriever import HybridRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ingest")


def save_chunks_json(chunks, filepath: Path) -> None:
    """Saves chunks in human-readable JSON format for inspection and auditing."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    serialized = [
        {
            "page_content": c.page_content,
            "metadata": c.metadata,
        }
        for c in chunks
    ]
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(serialized, f, indent=2, ensure_ascii=False)
    logger.info("Saved %d chunks to %s", len(chunks), filepath)


def main():
    logger.info("==================================================")
    logger.info("NORTHBRIDGE BANK - RAG INGESTION PIPELINE")
    logger.info("==================================================")

    raw_dir = PROJECT_ROOT / "raw"
    data_dir = PROJECT_ROOT / "data"
    chroma_dir = data_dir / "chroma_db"
    corpus_pkl = data_dir / "bm25_corpus.pkl"
    chunks_json = data_dir / "chunks.json"

    # 1. Parse PDFs with Docling
    logger.info("Step 1: Parsing PDF documents from %s...", raw_dir)
    page_documents = load_and_process_pdfs(raw_dir=raw_dir)
    logger.info("Total page documents extracted: %d", len(page_documents))

    # Print sample page metadata
    if page_documents:
        logger.info("Sample Page Metadata: %s", page_documents[0].metadata)

    # 2. Markdown-aware Chunking
    logger.info("Step 2: Chunking documents with Markdown boundaries...")
    chunks = chunk_documents(page_documents, chunk_size=1000, chunk_overlap=150)
    logger.info("Total chunks generated: %d", len(chunks))

    # Save JSON and Pickle copies of chunks
    save_chunks_json(chunks, chunks_json)

    # 3. Vector Store Ingestion (ChromaDB + Google Embeddings)
    logger.info("Step 3: Initializing Google Generative AI Embeddings & ChromaDB...")
    embedding_model = get_embedding_model()
    vector_store = ChromaVectorStore(
        persist_directory=chroma_dir,
        collection_name="northbridge_documents",
        embedding_model=embedding_model,
    )
    vector_store.reset()

    logger.info("Step 4: Indexing chunks in ChromaDB...")
    vector_store.add_documents(chunks)
    logger.info("ChromaDB total document count: %d", vector_store.count())

    # 4. Build & Save Hybrid Retriever
    logger.info("Step 5: Setting up Hybrid Retriever (BM25 + Chroma)...")
    hybrid = HybridRetriever(
        documents=chunks,
        vector_store=vector_store,
        weights=[0.5, 0.5],
        default_top_k=4,
    )
    hybrid.save_corpus(corpus_pkl)

    # 5. Verification Queries
    logger.info("==================================================")
    logger.info("VERIFICATION: HYBRID RETRIEVAL TESTS")
    logger.info("==================================================")

    test_queries = [
        ("What is the Business Plus monthly fee?", None),
        ("What is the monthly maintenance fee for Business Plus?", "current"),
        ("What was the 2025 overdraft fee?", "superseded"),
    ]

    for query, status_filter in test_queries:
        filter_str = f" [filter: status='{status_filter}']" if status_filter else " [unfiltered]"
        logger.info("\n--- Query: '%s'%s ---", query, filter_str)
        results = hybrid.search(query=query, top_k=3, status_filter=status_filter)
        logger.info("Retrieved %d documents:", len(results))
        for i, doc in enumerate(results, start=1):
            m = doc.metadata
            snippet = doc.page_content.replace("\n", " ")[:120]
            logger.info(
                "  [%d] Source: %s | Ver: %s | Page: %s | Status: %s | Content: %s...",
                i,
                m.get("source"),
                m.get("version"),
                m.get("page"),
                m.get("status"),
                snippet,
            )

    logger.info("==================================================")
    logger.info("INGESTION & HYBRID RETRIEVAL PIPELINE COMPLETE!")
    logger.info("==================================================")


if __name__ == "__main__":
    main()
