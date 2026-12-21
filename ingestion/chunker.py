"""
Markdown-aware and recursive text chunking preserving all document metadata.
"""
from __future__ import annotations

import logging
from typing import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# Markdown-aware split separators preserving headers, tables, and paragraphs
MARKDOWN_SEPARATORS = [
    "\n## ",
    "\n### ",
    "\n#### ",
    "\n\n",
    "\n",
    " ",
    "",
]


def chunk_documents(
    documents: Sequence[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """
    Splits page-level documents into smaller semantic chunks using Markdown-aware boundaries.
    Preserves all original metadata and attaches chunk_id and chunk_index.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=MARKDOWN_SEPARATORS,
        strip_whitespace=True,
    )

    chunks: list[Document] = []
    chunk_counter_by_doc: dict[str, int] = {}

    for doc in documents:
        doc_chunks = splitter.split_documents([doc])
        source = doc.metadata.get("source", "doc")
        page = doc.metadata.get("page", 1)

        for sub_chunk in doc_chunks:
            idx = chunk_counter_by_doc.get(source, 0) + 1
            chunk_counter_by_doc[source] = idx

            # Clone and enrich metadata
            chunk_meta = dict(sub_chunk.metadata)
            chunk_meta["chunk_index"] = idx
            chunk_meta["chunk_id"] = f"{source}_p{page}_c{idx}"

            chunks.append(
                Document(
                    page_content=sub_chunk.page_content,
                    metadata=chunk_meta,
                )
            )

    logger.info("Split %d parent page documents into %d chunks.", len(documents), len(chunks))
    return chunks
