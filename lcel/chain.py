"""
LCEL RAG Chain for executing LLM with structured AskResponse output.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

from app.models import AskResponse
from lcel.prompt import format_context, get_rag_prompt_template
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.vector_store import ChromaVectorStore

from langfuse.langchain import CallbackHandler

logger = logging.getLogger(__name__)

# Ensure environment variables are loaded
load_dotenv()
load_dotenv("app/.env")


_langfuse_client = None


def get_langfuse_client() -> Optional[Any]:
    """
    Initializes and caches the singleton Langfuse client if credentials are present.
    """
    global _langfuse_client
    if _langfuse_client is not None:
        return _langfuse_client

    pk = os.getenv("LANGFUSE_PUBLIC_KEY")
    sk = os.getenv("LANGFUSE_SECRET_KEY")
    if not pk or not sk:
        return None

    try:
        from langfuse import Langfuse
        host = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
        _langfuse_client = Langfuse(
            public_key=pk,
            secret_key=sk,
            host=host,
        )
        return _langfuse_client
    except Exception as e:
        logger.warning("Could not initialize Langfuse client: %s", e)
        return None


def get_langfuse_callback() -> Optional[CallbackHandler]:
    """
    Returns an initialized Langfuse CallbackHandler for LangChain / LCEL tracing
    hooked into the registered Langfuse client.
    """
    client = get_langfuse_client()
    if not client:
        return None

    try:
        return CallbackHandler()
    except Exception as e:
        logger.warning("Could not initialize Langfuse CallbackHandler: %s", e)
        return None


def flush_langfuse() -> None:
    """Flushes queued Langfuse traces to the server."""
    client = get_langfuse_client()
    if client:
        try:
            client.flush()
        except Exception as e:
            logger.warning("Error flushing Langfuse client: %s", e)

def get_default_llm(
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
) -> ChatGoogleGenerativeAI:
    """
    Returns an initialized Gemini Chat LLM.
    """
    key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Google API key not found. Please set GOOGLE_API_KEY in .env.")

    model_name = model or os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash")
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=key,
        temperature=temperature,
    )


def build_generation_chain(llm: Optional[Any] = None) -> Runnable:
    """
    Builds the core LCEL generation chain:
    Input: {"question": str, "docs": Sequence[Document]}
    Output: AskResponse (Pydantic model)
    """
    chat_llm = llm or get_default_llm()
    structured_llm = chat_llm.with_structured_output(AskResponse)
    prompt = get_rag_prompt_template()

    chain = (
        RunnablePassthrough.assign(
            context=lambda x: format_context(x["docs"]) if isinstance(x.get("docs"), (list, tuple)) else str(x.get("docs", "")),
            question=lambda x: str(x.get("question", "")),
        )
        | prompt
        | structured_llm
    )
    return chain


class NorthbridgeLCELRAG:
    """
    Complete LCEL RAG Pipeline:
    1. Retrieves relevant documents via HybridRetriever (BM25 + Chroma cosine similarity).
    2. Formats context with document metadata.
    3. Runs LCEL chain with Gemini structured output to return AskResponse.
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        llm: Optional[Any] = None,
        default_top_k: int = 4,
        default_status_filter: Optional[str] = "current",
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.llm = llm or get_default_llm()
        self.default_top_k = default_top_k
        self.default_status_filter = default_status_filter
        self.generation_chain = build_generation_chain(self.llm)

    def _build_execution_config(
        self,
        callbacks: Optional[list] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
        status_filter: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Builds LangChain RunnableConfig attaching Langfuse CallbackHandler, metadata, and tags.
        """
        config: dict[str, Any] = {
            "run_name": "Northbridge_RAG_Generation",
        }

        cb_list = list(callbacks or [])
        lf_callback = get_langfuse_callback()
        if lf_callback:
            cb_list.append(lf_callback)

        if cb_list:
            config["callbacks"] = cb_list

        metadata: dict[str, Any] = {}
        if user_id:
            metadata["user_id"] = user_id
        if session_id:
            metadata["session_id"] = session_id
        if status_filter:
            metadata["status_filter"] = status_filter
        if metadata:
            config["metadata"] = metadata

        if tags:
            config["tags"] = tags

        return config

    def ask(
        self,
        question: str,
        status_filter: Optional[str] = None,
        top_k: Optional[int] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
        callbacks: Optional[list] = None,
    ) -> AskResponse:
        """
        Synchronous execution: retrieves context and generates structured AskResponse.
        Includes Langfuse tracing when configured.
        """
        k = top_k or self.default_top_k
        sf = status_filter if status_filter is not None else self.default_status_filter

        logger.info("Executing LCEL RAG for query: '%s' (filter=%s, k=%d)", question, sf, k)
        docs = self.hybrid_retriever.search(query=question, top_k=k, status_filter=sf)
        logger.info("Retrieved %d context chunks.", len(docs))

        if not docs:
            return AskResponse(
                answer="I cannot answer this based on Northbridge Bank's current verified documentation.",
                citations=[],
                images=[],
                effective_date=None,
                is_superseded_warning=False,
            )

        config = self._build_execution_config(
            callbacks=callbacks,
            user_id=user_id,
            session_id=session_id,
            tags=tags,
            status_filter=sf,
        )

        response: AskResponse = self.generation_chain.invoke(
            {
                "question": question,
                "docs": docs,
            },
            config=config,
        )
        return response

    async def aask(
        self,
        question: str,
        status_filter: Optional[str] = None,
        top_k: Optional[int] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
        callbacks: Optional[list] = None,
    ) -> AskResponse:
        """
        Asynchronous execution for FastAPI endpoints:
        Retrieves context and invokes the LCEL generation chain asynchronously with Langfuse tracing.
        """
        k = top_k or self.default_top_k
        sf = status_filter if status_filter is not None else self.default_status_filter

        logger.info("Executing async LCEL RAG for query: '%s' (filter=%s, k=%d)", question, sf, k)
        docs = self.hybrid_retriever.search(query=question, top_k=k, status_filter=sf)
        logger.info("Retrieved %d context chunks.", len(docs))

        if not docs:
            return AskResponse(
                answer="I cannot answer this based on Northbridge Bank's current verified documentation.",
                citations=[],
                images=[],
                effective_date=None,
                is_superseded_warning=False,
            )

        config = self._build_execution_config(
            callbacks=callbacks,
            user_id=user_id,
            session_id=session_id,
            tags=tags,
            status_filter=sf,
        )

        response: AskResponse = await self.generation_chain.ainvoke(
            {
                "question": question,
                "docs": docs,
            },
            config=config,
        )
        return response

    @classmethod
    def from_stored(
        cls,
        chroma_dir: str | Path = "data/chroma_db",
        corpus_path: str | Path = "data/bm25_corpus.pkl",
        collection_name: str = "northbridge_documents",
        llm: Optional[Any] = None,
        default_status_filter: Optional[str] = "current",
        default_top_k: int = 4,
    ) -> NorthbridgeLCELRAG:
        """
        Factory method to initialize the entire pipeline from disk persistence in milliseconds.
        """
        vector_store = ChromaVectorStore(
            persist_directory=chroma_dir,
            collection_name=collection_name,
        )
        hybrid_retriever = HybridRetriever.load_corpus(
            vector_store=vector_store,
            filepath=corpus_path,
            default_top_k=default_top_k,
        )
        return cls(
            hybrid_retriever=hybrid_retriever,
            llm=llm,
            default_top_k=default_top_k,
            default_status_filter=default_status_filter,
        )
