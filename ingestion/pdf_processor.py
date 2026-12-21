"""
PDF-to-Markdown conversion via Docling and LangChain Document creation with page-level metadata.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from docling.document_converter import DocumentConverter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def extract_year_from_path(pdf_path: Path) -> str:
    """Extracts 4-digit year from PDF filename (e.g., '2025' or '2026'). Defaults to 'unknown'."""
    match = re.search(r"(202\d)", pdf_path.stem)
    return match.group(1) if match else "unknown"


def extract_documents_from_pdf(
    pdf_path: Path | str,
    converter: Optional[DocumentConverter] = None,
) -> list[Document]:
    """
    Parses a single PDF using Docling, converting each page to structured Markdown
    and wrapping it in a LangChain Document with the required metadata schema.
    """
    path = Path(pdf_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    logger.info("Parsing PDF with Docling: %s", path.name)
    if converter is None:
        converter = DocumentConverter()

    conv_result = converter.convert(path)
    doc = conv_result.document

    year = extract_year_from_path(path)
    status = (
        "current" if year == "2026"
        else "superseded" if year == "2025"
        else "unknown"
    )

    documents: list[Document] = []
    # Iterate through all pages in the Docling document
    page_numbers = sorted(doc.pages.keys()) if hasattr(doc, "pages") and doc.pages else [1]

    for page_number in page_numbers:
        page_md = doc.export_to_markdown(page_no=page_number).strip()
        if not page_md:
            logger.debug("Skipping empty page %d in %s", page_number, path.name)
            continue

        metadata = {
            "source": path.stem + ".pdf",
            "version": year,          # e.g., "2025" or "2026" (string)
            "document_year": year,    # string
            "page": int(page_number), # int
            "document_type": "bank_document",
            "file_type": "pdf",
            "status": status,
        }

        documents.append(
            Document(
                page_content=page_md,
                metadata=metadata,
            )
        )

    logger.info("Extracted %d page documents from %s", len(documents), path.name)
    return documents


def load_and_process_pdfs(raw_dir: Path | str = "raw") -> list[Document]:
    """
    Discovers all PDF documents in `raw_dir`, converts each with Docling,
    and returns a combined list of page-level Documents.
    """
    dir_path = Path(raw_dir).resolve()
    if not dir_path.exists():
        raise FileNotFoundError(f"Raw PDF directory not found: {dir_path}")

    pdf_files = sorted(dir_path.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF documents found in directory: {dir_path}")

    converter = DocumentConverter()
    all_documents: list[Document] = []

    for pdf_file in pdf_files:
        docs = extract_documents_from_pdf(pdf_file, converter=converter)
        all_documents.extend(docs)

    logger.info("Successfully processed %d PDFs into %d total page documents.", len(pdf_files), len(all_documents))
    return all_documents
