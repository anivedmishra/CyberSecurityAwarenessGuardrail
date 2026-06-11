"""
Chunking Strategies for CyberGuard RAG System
Compares: Fixed-size vs Recursive Character chunking
Selected final strategy: Recursive (better for policy/prose cybersecurity docs)
"""
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
)
from typing import List, Optional
from langchain_core.documents import Document


class ChunkingStrategies:
    """
    Two chunking strategies compared for this assignment.

    Strategy A — Fixed-size (CharacterTextSplitter):
        Simple, fast, splits at fixed character count.
        Risk: can cut mid-sentence breaking semantic meaning.

    Strategy B — Recursive Character (RecursiveCharacterTextSplitter):
        Tries separators in order (paragraphs → sentences → words).
        Preserves natural language boundaries. Selected for final agent.
    """

    @staticmethod
    def fixed_size(
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separator: str = "\n\n",
    ) -> CharacterTextSplitter:
        """
        Strategy A: Fixed-size chunking.

        Args:
            chunk_size:    Number of characters per chunk.
            chunk_overlap: Number of overlapping characters between chunks.
            separator:     Primary split character.

        Returns:
            CharacterTextSplitter instance.

        Best for:
            Uniform documents, quick baseline experiments.

        Drawbacks:
            Can split mid-sentence; loses semantic coherence.
        """
        return CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator=separator,
            length_function=len,
        )

    @staticmethod
    def recursive(
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        separators: Optional[List[str]] = None,
    ) -> RecursiveCharacterTextSplitter:
        """
        Strategy B: Recursive character chunking. ← SELECTED FOR FINAL AGENT

        Tries each separator in order until chunks are small enough.
        Preserves paragraph and sentence boundaries in policy documents.

        Args:
            chunk_size:    Target character count per chunk.
            chunk_overlap: Overlap between consecutive chunks.
            separators:    Ordered list of split tokens.

        Returns:
            RecursiveCharacterTextSplitter instance.

        Best for:
            Cybersecurity policy documents, awareness guides, prose-heavy PDFs.
        """
        if separators is None:
            separators = [
                "\n\n\n",  # Section breaks
                "\n\n",    # Paragraphs
                "\n",      # Lines
                ". ",      # Sentences
                "! ",
                "? ",
                "; ",
                ", ",
                " ",
                "",
            ]

        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
            is_separator_regex=False,
        )


def compare_strategies(documents: List[Document]) -> dict:
    """
    Run both strategies on a document set and return comparison metrics.
    Used for the PROJECT_REPORT.md chunking comparison section.

    Args:
        documents: List of loaded LangChain Document objects.

    Returns:
        dict with stats for each strategy.
    """
    results = {}

    # Strategy A: Fixed-size
    try:
        fixed = ChunkingStrategies.fixed_size(chunk_size=500, chunk_overlap=50)
        fixed_chunks = fixed.split_documents(documents)
        sizes_a = [len(c.page_content) for c in fixed_chunks]
        results["Fixed-size (500 chars, 50 overlap)"] = {
            "chunk_count": len(fixed_chunks),
            "avg_size": int(sum(sizes_a) / len(sizes_a)) if sizes_a else 0,
            "min_size": min(sizes_a) if sizes_a else 0,
            "max_size": max(sizes_a) if sizes_a else 0,
            "strategy": "CharacterTextSplitter",
        }
    except Exception as e:
        results["Fixed-size"] = {"error": str(e)}

    # Strategy B: Recursive
    try:
        recursive = ChunkingStrategies.recursive(chunk_size=800, chunk_overlap=100)
        recursive_chunks = recursive.split_documents(documents)
        sizes_b = [len(c.page_content) for c in recursive_chunks]
        results["Recursive (800 chars, 100 overlap)"] = {
            "chunk_count": len(recursive_chunks),
            "avg_size": int(sum(sizes_b) / len(sizes_b)) if sizes_b else 0,
            "min_size": min(sizes_b) if sizes_b else 0,
            "max_size": max(sizes_b) if sizes_b else 0,
            "strategy": "RecursiveCharacterTextSplitter",
        }
    except Exception as e:
        results["Recursive"] = {"error": str(e)}

    return results
