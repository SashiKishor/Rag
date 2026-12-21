"""
ChromaDB (persistent local SQLite directory) and GoogleGenerativeAIEmbeddings initialization, indexing, and loading.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

logger = logging.getLogger(__name__)

# Ensure environment variables are loaded
load_dotenv()
load_dotenv("app/.env")

DEFAULT_CHROMA_DIR = Path("data") / "chroma_db"
DEFAULT_COLLECTION_NAME = "northbridge_documents"
EMBEDDING_MODEL_NAME = "gemini-embedding-001"


def get_embedding_model(
    model_name: str = EMBEDDING_MODEL_NAME,
    api_key: Optional[str] = None,
) -> GoogleGenerativeAIEmbeddings:
    """
    Initializes and returns GoogleGenerativeAIEmbeddings with fallback support.
    """
    google_api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not google_api_key:
        raise ValueError(
            "Google API Key not found. Please set GOOGLE_API_KEY in .env or pass api_key."
        )

    # Candidate models to try in order of preference
    candidates = [model_name, "gemini-embedding-001", "models/gemini-embedding-001", "gemini-embedding-2", "models/text-embedding-004"]
    tried_errors = []

    for cand in candidates:
        try:
            emb = GoogleGenerativeAIEmbeddings(model=cand, google_api_key=google_api_key)
            return emb
        except Exception as e:
            tried_errors.append((cand, e))

    raise RuntimeError(f"Failed to initialize GoogleGenerativeAIEmbeddings: {tried_errors}")


class ChromaVectorStore:
    """
    Manages persistent local SQLite Chroma vector database with cosine similarity.
    """

    def __init__(
        self,
        persist_directory: Path | str = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model: Optional[Any] = None,
    ) -> None:
        self.persist_directory = Path(persist_directory).resolve()
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_model = embedding_model or get_embedding_model()

        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding_model,
            persist_directory=str(self.persist_directory),
            collection_metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaVectorStore initialized at %s (collection: %s)",
            self.persist_directory,
            self.collection_name,
        )

    def add_documents(
        self,
        documents: Sequence[Document],
        ids: Optional[list[str]] = None,
    ) -> list[str]:
        """
        Stores documents in the persistent Chroma vector store.
        """
        if not documents:
            logger.warning("No documents provided to add to Chroma.")
            return []

        doc_ids = ids or [
            doc.metadata.get("chunk_id") or f"{doc.metadata.get('source', 'doc')}_{i}"
            for i, doc in enumerate(documents)
        ]

        logger.info("Adding %d documents to Chroma collection '%s'...", len(documents), self.collection_name)
        result_ids = self.vector_store.add_documents(documents=list(documents), ids=doc_ids)
        logger.info("Successfully indexed %d chunks in ChromaDB.", len(result_ids))
        return result_ids

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None,
    ) -> list[Document]:
        """
        Performs cosine similarity search against the indexed Chroma store.
        """
        return self.vector_store.similarity_search(query=query, k=k, filter=filter)

    def as_retriever(self, search_kwargs: Optional[dict] = None):
        """
        Returns a LangChain retriever interface for the vector store.
        """
        kwargs = search_kwargs or {"k": 4}
        return self.vector_store.as_retriever(search_kwargs=kwargs)

    def reset(self) -> None:
        """Clears all documents in the collection for a fresh re-indexing."""
        try:
            self.vector_store.delete_collection()
            self.vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_model,
                persist_directory=str(self.persist_directory),
                collection_metadata={"hnsw:space": "cosine"},
            )
            logger.info("Chroma collection '%s' reset successfully.", self.collection_name)
        except Exception as e:
            logger.warning("Error resetting collection: %s", e)

    def count(self) -> int:
        """Returns the total number of documents in the collection."""
        return self.vector_store._collection.count()
