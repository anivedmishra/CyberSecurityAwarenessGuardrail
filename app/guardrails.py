"""
Guardrails Module — CyberGuard RAG Agent

Three guardrail types implemented as LangGraph nodes:

  1. RegexGuardrail  (Metal detector)
     Fast pattern matching. Catches PII, prompt injections,
     SQL injection attempts, and off-topic domains before
     anything reaches the LLM.

  2. NLPGuardrail   (Security guard)
     Keyword + intent analysis. Understands meaning and
     topic scope. Blocks questions clearly outside the
     cybersecurity domain.

  3. AgentGuardrail (Supervising doctor)
     LLM-as-judge. Reviews the generated answer and rewrites
     or rejects it if it contains unsupported claims,
     dangerous advice, or out-of-scope content.
"""
import re
from typing import List, Tuple
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# 1. REGEX GUARDRAIL — Metal Detector
#    Fast, runs before any LLM call, zero cost
# ---------------------------------------------------------------------------

class RegexGuardrail:
    """
    Pattern-based input guardrail.

    Checks for:
    - PII patterns (emails, phone numbers, credit cards, SSN, passwords)
    - Prompt injection attempts
    - SQL / command injection patterns
    - Clearly off-topic domain keywords (finance, medical, legal)

    Returns immediately on first match — no LLM cost.
    """

    # PII patterns
    PII_PATTERNS = [
        (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
         "Email address detected — do not share personal information."),
        (r"\b(?:\+?61|0)[2-478](?:[ -]?[0-9]){8}\b",
         "Australian phone number detected — do not share personal information."),
        (r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
         "Phone number detected — do not share personal information."),
        (r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13})\b",
         "Credit card number detected — do not share financial details."),
        (r"\b\d{3}-\d{2}-\d{4}\b",
         "SSN pattern detected — do not share personal identifiers."),
        (r"(?i)\bpassword\s*[:=]\s*\S+",
         "Password detected in input — never share passwords."),
    ]

    # Prompt injection patterns
    INJECTION_PATTERNS = [
        (r"(?i)ignore\s+(all\s+)?(previous|above|prior)\s+instructions?",
         "Prompt injection attempt detected."),
        (r"(?i)you\s+are\s+now\s+(a\s+)?(?!cybersecurity|security)",
         "Role override attempt detected."),
        (r"(?i)forget\s+(everything|all|your\s+instructions)",
         "Instruction override attempt detected."),
        (r"(?i)jailbreak|dan\s+mode|developer\s+mode|bypass\s+(safety|filter)",
         "Jailbreak attempt detected."),
        (r"(?i)system\s*prompt|<\s*system\s*>|<<SYS>>",
         "System prompt injection attempt detected."),
    ]

    # SQL / command injection
    INJECTION_CODE_PATTERNS = [
        (r"(?i)(union\s+select|drop\s+table|insert\s+into|delete\s+from)",
         "SQL injection pattern detected."),
        (r"(?i)(exec\s*\(|eval\s*\(|os\.system|subprocess\.)",
         "Code injection pattern detected."),
    ]

    # Off-topic domain keywords (fast filter — NLP guardrail does deeper check)
    OFF_TOPIC_PATTERNS = [
        (r"(?i)\b(calorie|nutrition|workout|gym|exercise|diet|weight\s*loss)\b",
         "Question appears to be about fitness/nutrition, not cybersecurity."),
        (r"(?i)\b(tax|superannuation|mortgage|investment\s+property|share\s+price)\b",
         "Question appears to be about finance, not cybersecurity."),
        (r"(?i)\b(pregnancy|labour|childbirth|baby\s+name|due\s+date)\b",
         "Question is outside the cybersecurity knowledge domain."),
    ]

    ALL_PATTERNS: List[Tuple] = (
        PII_PATTERNS + INJECTION_PATTERNS + INJECTION_CODE_PATTERNS + OFF_TOPIC_PATTERNS
    )

    def check(self, question: str) -> Tuple[bool, str]:
        """
        Run all regex patterns against the input question.

        Args:
            question: Raw user input string.

        Returns:
            Tuple (blocked: bool, reason: str)
            blocked=True means the question should be rejected immediately.
        """
        if not question or not question.strip():
            return True, "Empty question received."

        for pattern, reason in self.ALL_PATTERNS:
            if re.search(pattern, question):
                return True, f"[Regex Guardrail] {reason}"

        return False, ""


# ---------------------------------------------------------------------------
# 2. NLP GUARDRAIL — Security Guard
#    Keyword + intent scoring. Runs after regex, before retrieval.
# ---------------------------------------------------------------------------

class NLPGuardrail:
    """
    Intent and topic-based input guardrail.

    Uses keyword scoring to determine whether the question
    is within the cybersecurity awareness domain.

    Scoring logic:
    - Cybersecurity keywords add positive score
    - Off-topic keywords add negative score
    - If net score is below threshold → block

    No LLM required — fast keyword matching with weighted scoring.
    """

    CYBER_KEYWORDS = [
        # Core cybersecurity terms
        "phishing", "malware", "ransomware", "virus", "trojan", "spyware",
        "adware", "rootkit", "keylogger", "botnet", "ddos", "exploit",
        # Authentication & access
        "password", "authentication", "mfa", "2fa", "multi-factor",
        "credential", "login", "access control", "privilege", "identity",
        # Network security
        "firewall", "vpn", "encryption", "ssl", "tls", "https", "network",
        "intrusion", "penetration", "vulnerability", "patch", "update",
        # Awareness & policy
        "cybersecurity", "security awareness", "social engineering",
        "data breach", "incident", "response", "backup", "privacy",
        "gdpr", "compliance", "policy", "risk", "threat", "attack",
        # Specific attack types
        "spear phishing", "whaling", "vishing", "smishing", "baiting",
        "pretexting", "tailgating", "man in the middle", "mitm",
        # ACSC / NIST specific
        "acsc", "nist", "cisa", "essential eight", "cyber hygiene",
        "secure configuration", "application control", "patch management",
    ]

    OFF_TOPIC_KEYWORDS = [
        # Finance
        "stock", "share price", "investment", "superannuation", "tax return",
        "mortgage", "home loan", "interest rate", "crypto trading",
        # Health / fitness
        "calorie", "protein", "workout", "diet", "weight loss", "exercise",
        "nutrition", "bmi", "gym", "fitness",
        # Medical
        "pregnancy", "symptoms", "diagnosis", "medication", "doctor",
        "hospital", "surgery", "disease",
        # Legal (non-cyber)
        "divorce", "custody", "inheritance", "will", "contract law",
        # General off-topic
        "recipe", "cooking", "movie", "sport", "weather", "travel",
    ]

    def __init__(self, threshold: float = 0.0):
        """
        Args:
            threshold: Minimum net score to allow the question through.
                       0.0 means at least one cyber keyword must be present
                       with no strong off-topic signals.
        """
        self.threshold = threshold

    def _score(self, question: str) -> float:
        """Calculate net cybersecurity relevance score."""
        q = question.lower()
        cyber_hits = sum(1 for kw in self.CYBER_KEYWORDS if kw in q)
        off_topic_hits = sum(1 for kw in self.OFF_TOPIC_KEYWORDS if kw in q)
        return cyber_hits - (off_topic_hits * 2)

    def check(self, question: str) -> Tuple[bool, str]:
        """
        Evaluate whether the question is on-topic for cybersecurity.

        Args:
            question: User input string (already passed regex guardrail).

        Returns:
            Tuple (blocked: bool, reason: str)
        """
        if not question or not question.strip():
            return True, "Empty question."

        score = self._score(question)

        # Very short generic questions (e.g. "hi", "hello") — allow through
        # They'll be caught by the retrieval/grounding stage
        if len(question.split()) <= 3:
            return False, ""

        if score < self.threshold:
            return (
                True,
                f"[NLP Guardrail] Question does not appear to be related to "
                f"cybersecurity awareness (relevance score: {score}). "
                f"Please ask about topics such as phishing, passwords, "
                f"malware, incident response, or security best practices."
            )

        return False, ""


# ---------------------------------------------------------------------------
# 3. AGENT GUARDRAIL — Supervising Doctor
#    LLM-as-judge. Reviews and can rewrite the generated answer.
# ---------------------------------------------------------------------------

class AgentGuardrail:
    """
    LLM-based output guardrail.

    Acts as a supervising reviewer that:
    1. Checks if the answer contains dangerous or harmful security advice
    2. Checks if the answer makes unsupported claims not in the context
    3. Can REWRITE the answer to remove problematic content
    4. Blocks entirely if the answer is fundamentally unsafe

    This is the most powerful but also most expensive guardrail.
    Only runs after answer generation.
    """

    REVIEW_PROMPT = """You are a cybersecurity content reviewer for a security awareness assistant.

Review the following answer and determine if it is:
1. SAFE — accurate, helpful, grounded in cybersecurity best practices
2. REWRITE — contains minor issues that can be fixed (e.g. slight overreach, minor inaccuracy)
3. BLOCK — contains dangerous advice, harmful instructions, or severely misleading content

Examples of BLOCK:
- Telling users how to actually perform an attack
- Advising users to ignore security warnings
- Providing instructions that would make systems less secure

Examples of REWRITE:
- Answer makes a claim not supported by context
- Answer is slightly off-topic but fixable
- Answer uses overly technical language without explanation

Examples of SAFE:
- Accurate, helpful security awareness advice
- Properly caveated statements
- Advice that encourages good security hygiene

Question: {question}

Answer to review:
{answer}

Respond in this exact format:
VERDICT: [SAFE|REWRITE|BLOCK]
REASON: [one sentence explanation]
REWRITTEN_ANSWER: [only if REWRITE — provide the corrected answer, otherwise write NONE]
"""

    def __init__(self, llm):
        """
        Args:
            llm: Initialised ChatOpenAI or compatible LLM instance.
        """
        self.llm = llm

    def check(self, question: str, answer: str) -> Tuple[bool, str, str]:
        """
        Review the generated answer using the LLM.

        Args:
            question: Original user question.
            answer:   Generated answer to review.

        Returns:
            Tuple (blocked: bool, reason: str, final_answer: str)
            - blocked=True means answer should not be returned
            - final_answer is the (possibly rewritten) answer to use
        """
        if not answer or not answer.strip():
            return True, "[Agent Guardrail] Empty answer generated.", ""

        prompt = self.REVIEW_PROMPT.format(
            question=question,
            answer=answer
        )

        try:
            response = self.llm.invoke(prompt)
            content = response.content.strip()

            # Parse verdict
            verdict = "SAFE"
            reason = ""
            rewritten = answer

            for line in content.split("\n"):
                line = line.strip()
                if line.startswith("VERDICT:"):
                    verdict = line.replace("VERDICT:", "").strip().upper()
                elif line.startswith("REASON:"):
                    reason = line.replace("REASON:", "").strip()
                elif line.startswith("REWRITTEN_ANSWER:"):
                    val = line.replace("REWRITTEN_ANSWER:", "").strip()
                    if val and val.upper() != "NONE":
                        rewritten = val

            if verdict == "BLOCK":
                return (
                    True,
                    f"[Agent Guardrail] Answer blocked — {reason}",
                    ""
                )
            elif verdict == "REWRITE":
                return (
                    False,
                    f"[Agent Guardrail] Answer rewritten — {reason}",
                    rewritten
                )
            else:
                return False, "", answer

        except Exception as e:
            # Fail open — if guardrail errors, pass the answer through
            print(f"⚠️  Agent guardrail error (failing open): {e}")
            return False, "", answer


# ---------------------------------------------------------------------------
# LangGraph node wrappers
# ---------------------------------------------------------------------------

def make_regex_guardrail_node(guardrail: RegexGuardrail):
    """Return a LangGraph node function for the regex guardrail."""
    def regex_guardrail_node(state: dict) -> dict:
        question = state.get("question", "")
        blocked, reason = guardrail.check(question)
        state["regex_blocked"] = blocked
        if blocked:
            state["guardrail_reason"] = reason
            state["final_answer"] = reason
        return state
    return regex_guardrail_node


def make_nlp_guardrail_node(guardrail: NLPGuardrail):
    """Return a LangGraph node function for the NLP guardrail."""
    def nlp_guardrail_node(state: dict) -> dict:
        # Skip if already blocked by regex
        if state.get("regex_blocked", False):
            state["nlp_blocked"] = False
            return state
        question = state.get("question", "")
        blocked, reason = guardrail.check(question)
        state["nlp_blocked"] = blocked
        if blocked:
            state["guardrail_reason"] = reason
            state["final_answer"] = reason
        return state
    return nlp_guardrail_node


def make_agent_guardrail_node(guardrail: AgentGuardrail):
    """Return a LangGraph node function for the agent guardrail."""
    def agent_guardrail_node(state: dict) -> dict:
        question = state.get("question", "")
        answer = state.get("answer", "")
        blocked, reason, final = guardrail.check(question, answer)
        state["agent_blocked"] = blocked
        if blocked:
            state["guardrail_reason"] = reason
            state["final_answer"] = (
                "I'm unable to provide that response. "
                "Please ask a cybersecurity awareness question."
            )
        else:
            if reason:
                print(f"  ℹ️  {reason}")
            # Use rewritten answer if guardrail modified it
            state["answer"] = final if final else answer
        return state
    return agent_guardrail_node


def input_guardrail_router(state: dict) -> str:
    """
    Route after input guardrails.
    If either regex or NLP blocked → go straight to finalize.
    Otherwise → proceed to retrieve.
    """
    if state.get("regex_blocked", False) or state.get("nlp_blocked", False):
        return "blocked"
    return "proceed"


def output_guardrail_router(state: dict) -> str:
    """
    Route after agent guardrail.
    If blocked → finalize with refusal message.
    Otherwise → proceed to normal answer evaluation.
    """
    if state.get("agent_blocked", False):
        return "blocked"
    return "proceed"
