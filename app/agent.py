"""
CyberGuard RAG Agent
Full LangGraph workflow with three guardrail types:

  INPUT:
    [regex_guardrail]  ← Metal detector: PII, injections, off-topic patterns
    [nlp_guardrail]    ← Security guard: intent/topic scoring
  RETRIEVAL & EVAL:
    [retrieve] → [search_eval] → [generate]
  OUTPUT:
    [agent_guardrail]  ← Supervising doctor: LLM reviews and rewrites answer
    [answer_eval] → [decision] → [finalize / retry]
"""
import os
import yaml
from typing import List
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from colorama import Fore, Style, init

from app.graph import GraphState
from app.evaluation import (
    SearchEvaluator,
    AnswerEvaluator,
    check_search_thresholds,
    check_answer_thresholds,
)
from app.guardrails import (
    RegexGuardrail,
    NLPGuardrail,
    AgentGuardrail,
    make_regex_guardrail_node,
    make_nlp_guardrail_node,
    make_agent_guardrail_node,
    input_guardrail_router,
    output_guardrail_router,
)

init(autoreset=True)
load_dotenv()


class CyberGuardAgent:
    """
    Cybersecurity Awareness RAG Agent with three-layer guardrails.

    Layer 1 — RegexGuardrail:  Fast pattern matching (PII, injections)
    Layer 2 — NLPGuardrail:    Topic/intent scoring
    Layer 3 — AgentGuardrail:  LLM-as-judge output reviewer
    """

    def __init__(self, config_path: str = "config.yaml"):
        config_file = os.path.abspath(config_path)
        if not os.path.exists(config_file):
            raise FileNotFoundError(f"Config not found: {config_file}")

        with open(config_file, "r") as f:
            self.config = yaml.safe_load(f)

        self.eval_config = self.config.get("evaluation", {})
        self.max_retries = self.eval_config.get("max_retries", 2)

        # --- Embeddings ---
        model_name = self.config["embeddings"]["model_name"]
        try:
            self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        except Exception as e:
            raise RuntimeError(f"Failed to load embeddings '{model_name}': {e}")

        # --- Vectorstore ---
        persist_dir = self.config["vectordb"]["persist_directory"]
        collection = self.config["vectordb"]["collection_name"]
        try:
            self.vectorstore = Chroma(
                collection_name=collection,
                embedding_function=self.embeddings,
                persist_directory=persist_dir,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load vectorstore: {e}")

        # --- LLM ---
        try:
            self.llm = ChatOpenAI(
                model=self.config["llm"]["model"],
                temperature=self.config["llm"]["temperature"],
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialise LLM: {e}")

        # --- Evaluators ---
        self.search_evaluator = SearchEvaluator()
        self.answer_evaluator = AnswerEvaluator()

        # --- Guardrails ---
        self.regex_guardrail = RegexGuardrail()
        self.nlp_guardrail = NLPGuardrail(threshold=0.0)
        self.agent_guardrail = AgentGuardrail(llm=self.llm)

        # --- Prompts ---
        self.main_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are CyberGuard, an expert cybersecurity awareness assistant.

Answer the user's question using ONLY the information provided in the context below.

RULES:
1. Answer only from the context. Do not use outside knowledge.
2. If the answer is not in the context, say: "This information is not available in the knowledge base."
3. Cite source documents where possible (e.g. "According to [source]...").
4. Be concise, clear, and accurate.
5. Never speculate or invent facts.

Context:
{context}
"""),
            ("human", "{question}"),
        ])

        self.strict_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are CyberGuard, an expert cybersecurity awareness assistant.

Your previous answer may have included unsupported claims. Regenerate your answer
using STRICTLY and ONLY the information in the context below.

STRICT RULES:
1. Every sentence must be directly supported by the context.
2. If the context does not support a claim, omit it entirely.
3. Do NOT speculate, infer, or use external knowledge.
4. Prefer shorter, precise answers over longer unsupported ones.
5. Cite source documents (e.g. "According to [source]...").

Context:
{context}
"""),
            ("human", "{question}"),
        ])

    # ------------------------------------------------------------------
    # Graph nodes
    # ------------------------------------------------------------------

    def retrieve_node(self, state: GraphState) -> GraphState:
        """Retrieve relevant documents from ChromaDB."""
        query = state.get("rewritten_question") or state["question"]
        top_k = self.config["retrieval"]["top_k"]
        try:
            docs: List[Document] = self.vectorstore.similarity_search(query, k=top_k)
        except Exception as e:
            raise RuntimeError(f"Retrieval failed: {e}")

        state["context"] = docs
        state["sources"] = [
            {
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "N/A"),
            }
            for doc in docs
        ]
        return state

    def search_eval_node(self, state: GraphState) -> GraphState:
        """Evaluate retrieval quality: MRR, Precision, Recall, F1, NDCG."""
        context = state.get("context", [])
        try:
            scores = self.search_evaluator.evaluate_all(context)
        except Exception as e:
            print(f"{Fore.YELLOW}⚠️  Search eval error: {e}{Style.RESET_ALL}")
            scores = {"mrr": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "ndcg": 0.0}

        passed = check_search_thresholds(scores, self.eval_config.get("search", {}))
        state["search_scores"] = scores
        state["search_passed"] = passed
        self._log_search_scores(scores, passed)
        return state

    def rewrite_query_node(self, state: GraphState) -> GraphState:
        """Rewrite the query when search quality is below threshold."""
        original = state["question"]
        retry = state.get("retry_count", 0)
        try:
            rewrite_prompt = (
                f"Rewrite the following cybersecurity question to improve "
                f"document retrieval. Make it more specific and include "
                f"relevant technical terms.\n\nOriginal: {original}\n\nRewritten:"
            )
            response = self.llm.invoke(rewrite_prompt)
            rewritten = response.content.strip()
        except Exception as e:
            print(f"{Fore.YELLOW}⚠️  Query rewrite failed: {e}{Style.RESET_ALL}")
            rewritten = original + " cybersecurity policy best practices"

        print(f"{Fore.YELLOW}🔄 Query rewritten (retry {retry + 1}): {rewritten}{Style.RESET_ALL}")
        state["rewritten_question"] = rewritten
        state["retry_count"] = retry + 1
        return state

    def generate_node(self, state: GraphState) -> GraphState:
        """Generate an answer from retrieved context."""
        question = state["question"]
        context: List[Document] = state.get("context", [])

        if not context:
            state["answer"] = (
                "I could not find relevant information in the knowledge base "
                "to answer this question."
            )
            return state

        context_text = "\n\n".join(
            f"[Source: {doc.metadata.get('source', 'Unknown')}, "
            f"Page: {doc.metadata.get('page', 'N/A')}]\n{doc.page_content}"
            for doc in context
        )

        prompt = (
            self.strict_prompt if state.get("retry_count", 0) > 0
            else self.main_prompt
        )

        try:
            chain = prompt | self.llm
            response = chain.invoke({"context": context_text, "question": question})
            state["answer"] = response.content
        except Exception as e:
            raise RuntimeError(f"Answer generation failed: {e}")

        return state

    def answer_eval_node(self, state: GraphState) -> GraphState:
        """Evaluate answer: ROUGE-1, ROUGE-L, Grounding%, FP%."""
        answer = state.get("answer", "")
        context = state.get("context", [])
        try:
            scores = self.answer_evaluator.evaluate_all(answer, context)
        except Exception as e:
            print(f"{Fore.YELLOW}⚠️  Answer eval error: {e}{Style.RESET_ALL}")
            scores = {"rouge1": 0.0, "rougeL": 0.0, "grounding_pct": 0.0, "fp_pct": 100.0}

        passed = check_answer_thresholds(scores, self.eval_config.get("answer", {}))
        state["answer_scores"] = scores
        state["answer_passed"] = passed
        self._log_answer_scores(scores, passed)
        return state

    def decision_node(self, state: GraphState) -> str:
        """Route after answer evaluation."""
        retry_count = state.get("retry_count", 0)
        if retry_count >= self.max_retries:
            print(f"{Fore.YELLOW}⚠️  Max retries reached. Returning best answer.{Style.RESET_ALL}")
            return "finalize"
        if not state.get("search_passed", True):
            return "rewrite_query"
        if not state.get("answer_passed", True):
            return "regenerate"
        return "finalize"

    def finalize_node(self, state: GraphState) -> GraphState:
        """Set final_answer and log all scores."""
        state["final_answer"] = state.get("answer", "No answer generated.")
        print(f"\n{Fore.GREEN}{'='*50}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}✅ FINAL ANSWER APPROVED{Style.RESET_ALL}")
        print(f"{Fore.GREEN}{'='*50}{Style.RESET_ALL}")
        self._log_final_scores(state)
        return state

    def regenerate_node(self, state: GraphState) -> GraphState:
        """Increment retry count before answer regeneration."""
        state["retry_count"] = state.get("retry_count", 0) + 1
        print(f"{Fore.YELLOW}🔄 Regenerating answer (retry {state['retry_count']})...{Style.RESET_ALL}")
        return state

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def build_graph(self) -> StateGraph:
        """
        Build and compile the full LangGraph workflow.

        Graph structure:
          START
            → regex_guardrail ──[blocked]──────────────────────→ finalize → END
            → nlp_guardrail   ──[blocked]──────────────────────→ finalize → END
            → retrieve → search_eval → generate
            → agent_guardrail ──[blocked]──────────────────────→ finalize → END
            → answer_eval → decision ──[finalize]─────────────→ finalize → END
                                      ──[rewrite_query]─────→ retrieve (retry)
                                      ──[regenerate]────────→ generate (retry)
        """
        workflow = StateGraph(GraphState)

        # --- Input guardrail nodes ---
        workflow.add_node(
            "regex_guardrail",
            make_regex_guardrail_node(self.regex_guardrail)
        )
        workflow.add_node(
            "nlp_guardrail",
            make_nlp_guardrail_node(self.nlp_guardrail)
        )

        # --- RAG nodes ---
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("search_eval", self.search_eval_node)
        workflow.add_node("generate", self.generate_node)

        # --- Output guardrail node ---
        workflow.add_node(
            "agent_guardrail",
            make_agent_guardrail_node(self.agent_guardrail)
        )

        # --- Eval / retry nodes ---
        workflow.add_node("answer_eval", self.answer_eval_node)
        workflow.add_node("rewrite_query", self.rewrite_query_node)
        workflow.add_node("regenerate", self.regenerate_node)
        workflow.add_node("finalize", self.finalize_node)

        # --- Entry point ---
        workflow.set_entry_point("regex_guardrail")

        # --- Input guardrail routing ---
        workflow.add_conditional_edges(
            "regex_guardrail",
            input_guardrail_router,
            {"blocked": "finalize", "proceed": "nlp_guardrail"},
        )
        workflow.add_conditional_edges(
            "nlp_guardrail",
            input_guardrail_router,
            {"blocked": "finalize", "proceed": "retrieve"},
        )

        # --- RAG pipeline ---
        workflow.add_edge("retrieve", "search_eval")
        workflow.add_edge("search_eval", "generate")

        # --- Output guardrail routing ---
        workflow.add_conditional_edges(
            "generate",
            lambda s: "blocked" if s.get("agent_blocked") else "proceed",
            {"blocked": "finalize", "proceed": "agent_guardrail"},
        )
        workflow.add_conditional_edges(
            "agent_guardrail",
            output_guardrail_router,
            {"blocked": "finalize", "proceed": "answer_eval"},
        )

        # --- Answer eval routing ---
        workflow.add_conditional_edges(
            "answer_eval",
            self.decision_node,
            {
                "finalize": "finalize",
                "rewrite_query": "rewrite_query",
                "regenerate": "regenerate",
            },
        )

        # --- Retry loops ---
        workflow.add_edge("rewrite_query", "retrieve")
        workflow.add_edge("regenerate", "generate")
        workflow.add_edge("finalize", END)

        return workflow.compile()

    # ------------------------------------------------------------------
    # Public query interface
    # ------------------------------------------------------------------

    def query(self, question: str) -> dict:
        """
        Run a question through the full RAG pipeline with guardrails.

        Args:
            question: User question string.

        Returns:
            dict with question, answer, sources, search_scores, answer_scores,
            and guardrail_reason (if blocked).
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        graph = self.build_graph()

        initial_state: GraphState = {
            "question": question.strip(),
            "rewritten_question": None,
            "context": [],
            "answer": "",
            "sources": [],
            "search_scores": {},
            "answer_scores": {},
            "search_passed": False,
            "answer_passed": False,
            "retry_count": 0,
            "final_answer": "",
            "regex_blocked": False,
            "nlp_blocked": False,
            "agent_blocked": False,
            "guardrail_reason": "",
        }

        try:
            result = graph.invoke(initial_state)
        except Exception as e:
            raise RuntimeError(f"Graph execution failed: {e}")

        return {
            "question": question,
            "answer": result.get("final_answer", result.get("answer", "")),
            "sources": result.get("sources", []),
            "search_scores": result.get("search_scores", {}),
            "answer_scores": result.get("answer_scores", {}),
            "guardrail_reason": result.get("guardrail_reason", ""),
        }

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------

    def _log_search_scores(self, scores: dict, passed: bool) -> None:
        status = f"{Fore.GREEN}PASSED" if passed else f"{Fore.RED}FAILED"
        print(f"\n{Fore.CYAN}🔍 Search Evaluation [{status}{Fore.CYAN}]{Style.RESET_ALL}")
        for k, v in scores.items():
            print(f"   {k:<12}: {v}")

    def _log_answer_scores(self, scores: dict, passed: bool) -> None:
        status = f"{Fore.GREEN}PASSED" if passed else f"{Fore.RED}FAILED"
        print(f"\n{Fore.CYAN}📝 Answer Evaluation [{status}{Fore.CYAN}]{Style.RESET_ALL}")
        for k, v in scores.items():
            print(f"   {k:<16}: {v}")

    def _log_final_scores(self, state: GraphState) -> None:
        print(f"\n{Fore.CYAN}📊 Final Evaluation Scores:{Style.RESET_ALL}")
        print(f"   Search : {state.get('search_scores', {})}")
        print(f"   Answer : {state.get('answer_scores', {})}")
        print(f"   Retries: {state.get('retry_count', 0)}")
        if state.get("guardrail_reason"):
            print(f"   Guardrail: {state.get('guardrail_reason')}")
