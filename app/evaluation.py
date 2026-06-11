"""
Evaluation Module — CyberGuard RAG Agent
Implements search evaluation (MRR, Precision, Recall, F1, NDCG)
and answer evaluation (ROUGE-1, ROUGE-L, Grounding %, FP %).
"""
import math
from typing import List, Optional
from langchain_core.documents import Document

try:
    from rouge_score import rouge_scorer
except ImportError:
    rouge_scorer = None  # Handled gracefully below


# ---------------------------------------------------------------------------
# Search Evaluation
# ---------------------------------------------------------------------------

class SearchEvaluator:
    """
    Evaluates retrieval quality against a set of known relevant document IDs.

    Metrics implemented:
        MRR       — Mean Reciprocal Rank (ranking quality, first hit)
        Precision — Fraction of retrieved docs that are relevant
        Recall    — Fraction of relevant docs that were retrieved
        F1        — Harmonic mean of Precision and Recall
        NDCG      — Normalised Discounted Cumulative Gain (position-weighted)
    """

    def __init__(self, relevant_doc_ids: Optional[List[str]] = None):
        """
        Args:
            relevant_doc_ids: Ground-truth source filenames considered relevant
                              for the current question. If None, a heuristic
                              relevance check is used (non-empty content = relevant).
        """
        self.relevant_doc_ids = relevant_doc_ids or []

    def _is_relevant(self, doc: Document) -> bool:
        """Return True if a retrieved document is considered relevant."""
        if self.relevant_doc_ids:
            source = doc.metadata.get("source", "")
            return any(rid in source for rid in self.relevant_doc_ids)
        # Heuristic fallback: non-empty content is treated as relevant
        return bool(doc.page_content.strip())

    def mrr(self, retrieved_docs: List[Document]) -> float:
        """
        Mean Reciprocal Rank.
        Score = 1/rank of the first relevant document.
        Returns 0.0 if no relevant document is found.

        Range: 0–1. Good value: > 0.8
        """
        if not retrieved_docs:
            return 0.0
        for rank, doc in enumerate(retrieved_docs, start=1):
            if self._is_relevant(doc):
                return round(1.0 / rank, 4)
        return 0.0

    def precision(self, retrieved_docs: List[Document]) -> float:
        """
        Precision = relevant retrieved / total retrieved.

        Range: 0–1. Good value: > 0.8
        """
        if not retrieved_docs:
            return 0.0
        relevant_count = sum(1 for d in retrieved_docs if self._is_relevant(d))
        return round(relevant_count / len(retrieved_docs), 4)

    def recall(self, retrieved_docs: List[Document]) -> float:
        """
        Recall = relevant retrieved / total relevant available.
        Falls back to precision when ground truth set is unknown.

        Range: 0–1. Good value: > 0.7
        """
        if not retrieved_docs:
            return 0.0
        relevant_retrieved = sum(1 for d in retrieved_docs if self._is_relevant(d))
        total_relevant = len(self.relevant_doc_ids) if self.relevant_doc_ids else relevant_retrieved
        if total_relevant == 0:
            return 0.0
        return round(min(relevant_retrieved / total_relevant, 1.0), 4)

    def f1(self, retrieved_docs: List[Document]) -> float:
        """
        F1 = harmonic mean of Precision and Recall.

        Range: 0–1. Good value: > 0.7
        """
        p = self.precision(retrieved_docs)
        r = self.recall(retrieved_docs)
        if p + r == 0:
            return 0.0
        return round(2 * p * r / (p + r), 4)

    def ndcg(self, retrieved_docs: List[Document]) -> float:
        """
        Normalised Discounted Cumulative Gain.
        Rewards relevant documents appearing at higher ranks.

        Range: 0–1. Good value: > 0.8
        """
        if not retrieved_docs:
            return 0.0

        def dcg(relevances: List[int]) -> float:
            return sum(
                rel / math.log2(i + 2)
                for i, rel in enumerate(relevances)
            )

        relevances = [1 if self._is_relevant(d) else 0 for d in retrieved_docs]
        ideal = sorted(relevances, reverse=True)

        actual_dcg = dcg(relevances)
        ideal_dcg = dcg(ideal)

        if ideal_dcg == 0:
            return 0.0
        return round(actual_dcg / ideal_dcg, 4)

    def evaluate_all(self, retrieved_docs: List[Document]) -> dict:
        """
        Run all five search metrics and return a summary dict.

        Args:
            retrieved_docs: Documents returned by the retriever.

        Returns:
            dict with keys: mrr, precision, recall, f1, ndcg
        """
        if not isinstance(retrieved_docs, list):
            raise TypeError("retrieved_docs must be a list of Document objects.")

        return {
            "mrr": self.mrr(retrieved_docs),
            "precision": self.precision(retrieved_docs),
            "recall": self.recall(retrieved_docs),
            "f1": self.f1(retrieved_docs),
            "ndcg": self.ndcg(retrieved_docs),
        }


# ---------------------------------------------------------------------------
# Answer Evaluation
# ---------------------------------------------------------------------------

class AnswerEvaluator:
    """
    Evaluates answer quality against a reference answer and retrieved context.

    Metrics implemented:
        ROUGE-1     — Unigram overlap with reference
        ROUGE-L     — Longest Common Subsequence with reference
        Grounding % — How many retrieved chunks support the answer
        FP %        — Estimated hallucination rate (unsupported sentences)
    """

    def rouge_scores(self, answer: str, reference: str) -> dict:
        """
        Compute ROUGE-1 and ROUGE-L F1 scores.

        Args:
            answer:    Generated answer text.
            reference: Expected/reference answer text.

        Returns:
            dict with rouge1 and rougeL F1 scores, or 0.0 on error.

        Range: 0–1. Good values: ROUGE-1 > 0.5, ROUGE-L > 0.4
        """
        if not answer or not reference:
            return {"rouge1": 0.0, "rougeL": 0.0}

        if rouge_scorer is None:
            print("⚠️  rouge_score not installed — pip install rouge-score")
            return {"rouge1": 0.0, "rougeL": 0.0}

        try:
            scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
            scores = scorer.score(reference, answer)
            return {
                "rouge1": round(scores["rouge1"].fmeasure, 4),
                "rougeL": round(scores["rougeL"].fmeasure, 4),
            }
        except Exception as e:
            print(f"⚠️  ROUGE scoring error: {e}")
            return {"rouge1": 0.0, "rougeL": 0.0}

    def grounding_score(self, answer: str, context_docs: List[Document]) -> float:
        """
        Grounding % — percentage of retrieved chunks whose content
        overlaps meaningfully with the generated answer.

        Logic: a chunk is considered supporting if ≥ 2 of its significant
        words (length > 4) appear in the answer.

        Args:
            answer:       Generated answer text.
            context_docs: Documents retrieved from the vectorstore.

        Returns:
            Float 0–100. Good value: > 80.
        """
        if not answer or not context_docs:
            return 0.0

        answer_lower = answer.lower()
        supporting = 0

        for doc in context_docs:
            try:
                words = [
                    w.lower()
                    for w in doc.page_content.split()
                    if len(w) > 4
                ]
                if not words:
                    continue
                # At least 2 significant words from chunk appear in answer
                overlap = sum(1 for w in words if w in answer_lower)
                if overlap >= 2:
                    supporting += 1
            except Exception:
                continue

        return round((supporting / len(context_docs)) * 100, 2)

    def false_positive_score(self, answer: str, context_docs: List[Document]) -> float:
        """
        FP % — estimated hallucination rate.
        Measures the percentage of answer sentences that have NO meaningful
        overlap with any retrieved chunk.

        Args:
            answer:       Generated answer text.
            context_docs: Retrieved documents used for generation.

        Returns:
            Float 0–100. Good value: < 10.
        """
        if not answer or not context_docs:
            return 0.0

        sentences = [s.strip() for s in answer.split(".") if len(s.strip()) > 10]
        if not sentences:
            return 0.0

        all_context = " ".join(d.page_content.lower() for d in context_docs)
        unsupported = 0

        for sentence in sentences:
            words = [w.lower() for w in sentence.split() if len(w) > 4]
            if not words:
                continue
            overlap = sum(1 for w in words if w in all_context)
            # Sentence is unsupported if fewer than 2 words match context
            if overlap < 2:
                unsupported += 1

        return round((unsupported / len(sentences)) * 100, 2)

    def evaluate_all(
        self,
        answer: str,
        context_docs: List[Document],
        reference: str = "",
    ) -> dict:
        """
        Run all answer metrics and return a summary dict.

        Args:
            answer:       Generated answer string.
            context_docs: Retrieved documents.
            reference:    Optional reference answer for ROUGE scoring.

        Returns:
            dict with keys: rouge1, rougeL, grounding_pct, fp_pct
        """
        if not isinstance(answer, str):
            raise TypeError("answer must be a string.")
        if not isinstance(context_docs, list):
            raise TypeError("context_docs must be a list of Document objects.")

        rouge = self.rouge_scores(answer, reference) if reference else {"rouge1": 0.0, "rougeL": 0.0}

        return {
            "rouge1": rouge["rouge1"],
            "rougeL": rouge["rougeL"],
            "grounding_pct": self.grounding_score(answer, context_docs),
            "fp_pct": self.false_positive_score(answer, context_docs),
        }


# ---------------------------------------------------------------------------
# Threshold checker
# ---------------------------------------------------------------------------

def check_search_thresholds(scores: dict, thresholds: dict) -> bool:
    """
    Return True if all search scores meet their configured thresholds.

    Args:
        scores:     Output of SearchEvaluator.evaluate_all().
        thresholds: Dict from config['evaluation']['search'].
    """
    checks = [
        scores.get("mrr", 0) >= thresholds.get("mrr_threshold", 0.8),
        scores.get("precision", 0) >= thresholds.get("precision_threshold", 0.8),
        scores.get("recall", 0) >= thresholds.get("recall_threshold", 0.7),
        scores.get("f1", 0) >= thresholds.get("f1_threshold", 0.7),
        scores.get("ndcg", 0) >= thresholds.get("ndcg_threshold", 0.8),
    ]
    return all(checks)


def check_answer_thresholds(scores: dict, thresholds: dict) -> bool:
    """
    Return True if all answer scores meet their configured thresholds.

    Args:
        scores:     Output of AnswerEvaluator.evaluate_all().
        thresholds: Dict from config['evaluation']['answer'].
    """
    checks = [
        scores.get("grounding_pct", 0) >= thresholds.get("grounding_threshold", 80.0),
        scores.get("fp_pct", 100) <= thresholds.get("fp_threshold", 10.0),
    ]
    return all(checks)
