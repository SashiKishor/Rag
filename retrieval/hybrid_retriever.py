"""
Hybrid retriever combining BM25 (BM25Retriever) and Chroma cosine similarity search
via EnsembleRetriever with optional metadata filtering support for 'status'.
"""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Optional, Sequence

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from retrieval.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


def build_hybrid_retriever(
    documents: Sequence[Document],
    vector_store: ChromaVectorStore,
    weights: list[float] = [0.5, 0.5],
    top_k: int = 4,
    status_filter: Optional[str] = None,
) -> EnsembleRetriever:
    """
    Builds an EnsembleRetriever combining BM25 keyword matching and Chroma dense cosine similarity.
    Optionally applies a metadata filter on document 'status' (e.g. 'current' or 'superseded').
    """
    # 1. Filter documents for BM25 if status_filter is requested
    if status_filter:
        bm25_docs = [
            doc for doc in documents
            if doc.metadata.get("status") == status_filter
        ]
        if not bm25_docs:
            logger.warning("No documents matched status_filter='%s' for BM25; using all docs.", status_filter)
            bm25_docs = list(documents)
        chroma_search_kwargs: dict[str, Any] = {
            "k": top_k,
            "filter": {"status": status_filter},
        }
    else:
        bm25_docs = list(documents)
        chroma_search_kwargs = {"k": top_k}

    # 2. Build BM25 retriever
    bm25_retriever = BM25Retriever.from_documents(bm25_docs, k=top_k)

    # 3. Build Chroma retriever with optional search kwargs
    chroma_retriever = vector_store.as_retriever(search_kwargs=chroma_search_kwargs)

    # 4. Combine via EnsembleRetriever with reciprocal rank fusion
    ensemble = EnsembleRetriever(
        retrievers=[bm25_retriever, chroma_retriever],
        weights=weights,
    )
    logger.info(
        "Built Hybrid EnsembleRetriever (BM25 docs: %d, Chroma top_k: %d, filter: %s, weights: %s)",
        len(bm25_docs),
        top_k,
        status_filter,
        weights,
    )
    return ensemble


class HybridRetriever:
    """
    Stateful manager for the hybrid retriever pipeline, supporting runtime
    status filtering and corpus serialization for instant reloading.
    """

    def __init__(
        self,
        documents: Sequence[Document],
        vector_store: ChromaVectorStore,
        weights: list[float] = [0.5, 0.5],
        default_top_k: int = 4,
    ) -> None:
        self.documents = list(documents)
        self.vector_store = vector_store
        self.weights = weights
        self.default_top_k = default_top_k

    def get_retriever(
        self,
        status_filter: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> EnsembleRetriever:
        """Generates an EnsembleRetriever for specific query criteria."""
        k = top_k or self.default_top_k
        return build_hybrid_retriever(
            documents=self.documents,
            vector_store=self.vector_store,
            weights=self.weights,
            top_k=k,
            status_filter=status_filter,
        )

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        status_filter: Optional[str] = None,
    ) -> list[Document]:
        """Executes a hybrid search query returning ranked deduplicated documents."""
        retriever = self.get_retriever(status_filter=status_filter, top_k=top_k)
        return retriever.invoke(query)

    def save_corpus(self, filepath: Path | str = "data/bm25_corpus.pkl") -> None:
        """Persists the document corpus to disk for instant loading without re-parsing PDFs."""
        path = Path(filepath).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.documents, f)
        logger.info("Saved %d corpus chunks to %s", len(self.documents), path)

    @classmethod
    def load_corpus(
        cls,
        vector_store: ChromaVectorStore,
        filepath: Path | str = "data/bm25_corpus.pkl",
        weights: list[float] = [0.5, 0.5],
        default_top_k: int = 4,
    ) -> HybridRetriever:
        """Loads corpus from disk and initializes HybridRetriever."""
        path = Path(filepath).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Corpus file not found: {path}")

        with open(path, "rb") as f:
            documents = pickle.load(f)
        logger.info("Loaded %d corpus chunks from %s", len(documents), path)
        return cls(
            documents=documents,
            vector_store=vector_store,
            weights=weights,
            default_top_k=default_top_k,
        )
