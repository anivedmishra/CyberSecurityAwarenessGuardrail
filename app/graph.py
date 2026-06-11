"""
LangGraph State Machine
Defines the RAG workflow state for the CyberGuard agent:

Regex Guardrail → NLP Guardrail → Retrieve → Search Eval
  → Generate → Answer Eval → Agent Guardrail → Decision → Final/Retry
"""
from typing import TypedDict, List, Optional
from langchain_core.documents import Document


class GraphState(TypedDict):
    """
    State schema for the CyberGuard RAG graph.

    Attributes:
        question:              Original user question
        rewritten_question:    Query-expanded or rewritten version used on retry
        context:               Retrieved document chunks
        answer:                Generated answer text
        sources:               Source metadata for citations
        search_scores:         Dict of search evaluation metric scores
        answer_scores:         Dict of answer evaluation metric scores
        search_passed:         Whether search quality met all thresholds
        answer_passed:         Whether answer quality met all thresholds
        retry_count:           Number of retries attempted so far
        final_answer:          The approved final answer returned to the user

        # Guardrail fields
        regex_blocked:         True if regex guardrail blocked the input
        nlp_blocked:           True if NLP guardrail blocked the input
        agent_blocked:         True if agent guardrail blocked the output
        guardrail_reason:      Human-readable reason for any guardrail block
    """
    question: str
    rewritten_question: Optional[str]
    context: List[Document]
    answer: str
    sources: List[dict]
    search_scores: dict
    answer_scores: dict
    search_passed: bool
    answer_passed: bool
    retry_count: int
    final_answer: str

    # Guardrail fields
    regex_blocked: bool
    nlp_blocked: bool
    agent_blocked: bool
    guardrail_reason: str
