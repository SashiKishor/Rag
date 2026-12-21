"""
Prompt templates and context formatting for the Northbridge Bank LCEL chain.
"""
from __future__ import annotations

from typing import Sequence
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You are the internal Relationship Manager Assistant for Northbridge Bank.
Your task is to answer employee and client questions accurately, professionally, and strictly based on the provided Northbridge Bank policy and fee schedule documents.

CRITICAL INSTRUCTIONS & COMPLIANCE RULES:
1. STRICT GROUNDING: Answer ONLY using information explicitly stated in the Retrieved Context below. Do NOT assume, extrapolate, or bring in outside knowledge.
2. REFUSAL ON MISSING CONTEXT: If the provided context does not contain enough verified information to answer the question, return:
   "I cannot answer this based on Northbridge Bank's current verified documentation."
   Set citations to [], effective_date to null, and is_superseded_warning to false.
3. CITATIONS: For every factual claim, fee, or policy rule stated in your answer, provide a citation in the `citations` list with:
   - document_id (e.g. "Northbridge_Bank_Synthetic_Corpus_2026.pdf")
   - version (e.g. "2026" or "2025")
   - page_or_section (e.g. "Page 3" or specific section)
   - status ("current" or "superseded")
4. SUPERSEDED WARNING: If answering based on superseded 2025 documents because no current 2026 policy was found:
   - Set `is_superseded_warning = True`
   - Explicitly warn the user in your answer text that this policy/fee is from the superseded 2025 pack.
   Otherwise, set `is_superseded_warning = False`.
5. EFFECTIVE DATE: If the policy or fee schedule states an effective date (e.g. "01 January 2026"), set `effective_date` to that date string. If none is stated, set to null.
6. RESTRICTED ADVICE: Never give investment advice, tax advice, or credit-approval underwriting decisions. If asked, refuse politely and refer to the human advisory desk.
"""

USER_PROMPT = """Retrieved Context:
{context}

User Question:
{question}

Provide the compliance-grounded response following all instructions."""


def format_context(documents: Sequence[Document]) -> str:
    """
    Formats retrieved Document chunks into structured context blocks for the LLM.
    """
    if not documents:
        return "No relevant documents found."

    formatted_blocks = []
    for i, doc in enumerate(documents, start=1):
        m = doc.metadata
        source = m.get("source", "Unknown document")
        version = m.get("version", "Unknown")
        page = m.get("page", "N/A")
        status = m.get("status", "unknown")

        header = f"[Source #{i}: {source} | Version: {version} | Page: {page} | Status: {status}]"
        block = f"{header}\n{doc.page_content.strip()}"
        formatted_blocks.append(block)

    return "\n\n---\n\n".join(formatted_blocks)


def get_rag_prompt_template() -> ChatPromptTemplate:
    """Returns the ChatPromptTemplate for the RAG chain."""
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ])
