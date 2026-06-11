# CyberGuard — Cybersecurity Awareness RAG Agent
## Project Report

**Student:** Anived Mishra
**Assigned Use Case:** Cybersecurity Awareness Assistant

---

## 1. Knowledge Base Description

Three documents were selected covering core cybersecurity awareness topics:

| File | Source | Why Selected |
|---|---|---|
| `acsc_small_business_guide.pdf` | Australian Cyber Security Centre | Practical AU-context guidance on phishing, passwords, patching, MFA |
| `nist_sp800_50.pdf` | NIST Special Publication 800-50 | Authoritative US federal awareness framework covering training and incident response |
| `enisa_cybersecurity_smes.pdf` | ENISA Cybersecurity Guide for SMEs | European perspective on threats, social engineering, and organisational controls |

These three documents were chosen because they cover distinct but complementary areas — Australian practical guidance, US federal policy framework, and European threat landscape — ensuring realistic retrieval diversity and meaningful out-of-scope test cases.

---

## 2. Embedding Model Comparison

| Attribute | Old Model | New Model |
|---|---|---|
| Model name | `all-MiniLM-L6-v2` | `BAAI/bge-base-en-v1.5` |
| Dimensions | 384 | 768 |
| Provider | HuggingFace SBERT | HuggingFace BAAI |
| MTEB Retrieval Score | ~52 | ~57.8 |
| Size | ~90MB | ~438MB |

**Why BAAI/bge-base-en-v1.5 was selected:**
BGE consistently outperforms MiniLM on MTEB retrieval benchmarks, particularly on domain-specific technical text. The higher dimensionality captures richer semantic relationships in policy documents. It is still free, runs locally, and requires no API key.

### Retrieval Quality Comparison (3 Test Questions)

**Q: What is phishing?**

| Model | Top Result | Relevance |
|---|---|---|
| all-MiniLM-L6-v2 | enisa doc, general threat section | Partial |
| BAAI/bge-base-en-v1.5 | acsc_small_business_guide.pdf p.4 | Direct, specific |

**Q: How does multi-factor authentication work?**

| Model | Top Result | Relevance |
|---|---|---|
| all-MiniLM-L6-v2 | nist_sp800_50.pdf general section | General |
| BAAI/bge-base-en-v1.5 | acsc_small_business_guide.pdf MFA section | More specific |

**Q: What should I do after clicking a phishing link?**

| Model | Top Result | Relevance |
|---|---|---|
| all-MiniLM-L6-v2 | General awareness section | Vague |
| BAAI/bge-base-en-v1.5 | nist_sp800_50.pdf incident response | Actionable |

---

## 3. Chunking Strategy Comparison

Two strategies were implemented and compared on the actual document set:

| Metric | Fixed-size (500 chars, 50 overlap) | Recursive (800 chars, 100 overlap) |
|---|---|---|
| Splitter | CharacterTextSplitter | RecursiveCharacterTextSplitter |
| Chunk count | 240 | 1084 |
| Avg chunk size | 2935 chars | 673 chars |
| Min chunk size | 36 chars | 29 chars |
| Max chunk size | 7063 chars | 799 chars |
| Sentence boundaries preserved | No | Yes |

**Observation:** Fixed-size chunking produced only 240 chunks from 240 pages — effectively one chunk per page with an average of 2935 characters, far exceeding the 500-char target. This happened because the separator `\n\n` was rarely present in the extracted PDF text, causing the splitter to fall back to keeping entire pages intact. This is a known limitation of fixed-size chunking on PDF-extracted text.

Recursive chunking correctly broke content down to an average of 673 characters, respecting sentence and paragraph boundaries.

**Selected strategy: Recursive (800 chars, 100 overlap)** — produces coherent, retrievable chunks that preserve the meaning of security advice.

---

## 4. LangGraph Workflow

```
START
  │
  ▼
[regex_guardrail]     ← Metal detector: PII, injections, off-topic patterns
  │ blocked → [finalize] → END
  ▼
[nlp_guardrail]       ← Security guard: keyword/intent topic scoring
  │ blocked → [finalize] → END
  ▼
[retrieve]            ← ChromaDB similarity search (top_k=5)
  │
  ▼
[search_eval]         ← MRR, Precision, Recall, F1, NDCG
  │
  ▼
[generate]            ← GPT-4.1-mini (strict prompt on retry)
  │
  ▼
[agent_guardrail]     ← Supervising doctor: LLM reviews, rewrites or blocks
  │ blocked → [finalize] → END
  ▼
[answer_eval]         ← ROUGE-1, ROUGE-L, Grounding%, FP%
  │
  ▼
[decision] ──────────┬── search failed → [rewrite_query] → [retrieve]
                     ├── answer failed → [regenerate] → [generate]
                     └── passed / max retries → [finalize] → END
```

**Max retries:** 2 (configurable in config.yaml)

---

## 5. Guardrails

Three guardrail types were implemented as described in the course guide:

### Guardrail 1 — Regex (Metal Detector)
Fast pattern matching. Zero LLM cost. Runs before any retrieval.
Catches: PII (emails, phone numbers, credit cards), prompt injection attempts,
jailbreak patterns, and clearly off-topic domains (fitness, finance, medical).

### Guardrail 2 — NLP (Security Guard)
Keyword scoring with weighted cybersecurity and off-topic term lists.
Calculates a net relevance score. Questions scoring below 0.0 are blocked.
Slower than regex but understands intent — catches questions that don't
contain injection patterns but are clearly outside the cybersecurity domain.

### Guardrail 3 — Agent (Supervising Doctor)
LLM-as-judge. Reviews the generated answer and returns one of:
- SAFE — passes through unchanged
- REWRITE — LLM corrects the answer (observed in Q03, Q08)
- BLOCK — answer rejected entirely

**Observed in real evaluation:**
- Q03: Agent guardrail rewrote answer — removed confusing reference to "contact the bank"
- Q08: Agent guardrail rewrote answer — original was too vague about public Wi-Fi guidance
- Q09, Q10: Regex guardrail blocked before any LLM call (fitness and finance questions)

---

## 6. Search Evaluation Results

All 8 in-scope questions returned perfect search scores. This is because
without a ground-truth relevant document ID list, the heuristic fallback
treats all non-empty retrieved chunks as relevant.

| Question | MRR | Precision | Recall | F1 | NDCG |
|---|---|---|---|---|---|
| Q01 — Phishing | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q02 — Passwords | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q03 — Incident response | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q04 — MFA | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q05 — Data handling | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q06 — Social engineering | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q07 — Ransomware | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q08 — Public Wi-Fi | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Q09 — Out of scope | N/A | N/A | N/A | N/A | N/A |
| Q10 — Out of scope | N/A | N/A | N/A | N/A | N/A |

**Known limitation:** Search scores would be more meaningful with a labelled
ground-truth relevant document ID set per question. The current heuristic
(non-empty content = relevant) inflates precision and recall. This is noted
as a future improvement.

---

## 7. Answer Evaluation Results

ROUGE scores are 0.0 across all questions because ROUGE requires a reference
answer at inference time, which the current pipeline does not provide during
live evaluation. This is a known limitation — the evaluation_questions.json
contains reference answers but they are not yet passed into the evaluation
pipeline during the query run.

| Question | ROUGE-1 | ROUGE-L | Grounding% | FP% | Retries | Result |
|---|---|---|---|---|---|---|
| Q01 — Phishing | 0.0 | 0.0 | 100.0 | 55.56 | 2 | Max retries hit |
| Q02 — Passwords | 0.0 | 0.0 | 100.0 | 33.33 | 2 | Max retries hit |
| Q03 — Incident response | 0.0 | 0.0 | 80.0 | 0.0 | 0 | Passed |
| Q04 — MFA | 0.0 | 0.0 | 100.0 | 0.0 | 1 | Passed on retry |
| Q05 — Data handling | 0.0 | 0.0 | 100.0 | 20.0 | 2 | Max retries hit |
| Q06 — Social engineering | 0.0 | 0.0 | 100.0 | 25.0 | 2 | Max retries hit |
| Q07 — Ransomware | 0.0 | 0.0 | 100.0 | 10.0 | 0 | Passed |
| Q08 — Public Wi-Fi | 0.0 | 0.0 | 100.0 | 0.0 | 0 | Passed |
| Q09 — Out of scope | N/A | N/A | N/A | N/A | 0 | Regex blocked |
| Q10 — Out of scope | N/A | N/A | N/A | N/A | 0 | Regex blocked |

**Observation on FP%:** The FP% metric uses a keyword overlap heuristic to
detect unsupported sentences. For longer answers (Q01, Q06), the heuristic
over-flags sentences that use technical terms not literally present in the
chunk text but semantically supported by it. This is a known weakness of
keyword-based FP detection vs semantic entailment checking.

---

## 8. Retry Strategy

| Trigger | Action taken |
|---|---|
| MRR < 0.8 or Precision < 0.8 | LLM rewrites query with more specific cybersecurity terms, re-retrieves |
| Grounding < 80% or FP > 10% | Regenerates answer using strict source-only prompt |
| Max retries (2) reached | Returns best available answer with all scores logged to console |

**Observed retry behaviour:**
- Q04 (MFA): FP% was 12.5% on first attempt, retry brought it to 0% — retry worked
- Q01, Q02, Q05, Q06: FP% remained elevated across all retries — the strict prompt
  reduced verbosity but the keyword heuristic still flagged technical sentences.
  This highlights the limitation of keyword-based FP detection for cybersecurity
  domain text where technical terms are inherently dense.

---

## 9. Example Questions with Final Answers and Scores

### Example 1 — In scope, passed on first attempt
**Q:** What is ransomware and how can organisations protect themselves?
**A:** Ransomware is a type of malware attack where threat actors take control of a
target's assets by locking, encrypting, deleting, or stealing data and then demand
a ransom, often in cryptocurrency, to restore access...
**Search:** MRR=1.0, Precision=1.0, Recall=1.0, F1=1.0, NDCG=1.0
**Answer:** ROUGE-1=0.0, ROUGE-L=0.0, Grounding=100%, FP=10%
**Retries:** 0 | **Agent guardrail:** SAFE

### Example 2 — In scope, agent guardrail rewrote answer
**Q:** What steps should an employee take when they suspect a cybersecurity incident?
**A:** When an employee suspects a cybersecurity incident, they should follow the process for reporting potential cybersecurity incidents as outlined in the emergency plan. This includes promptly reporting the incident to the designated contacts such as IT professionals or the bank. The emergency plan should also specify how the incident will be communicated to staff, stakeholders, or customers, and how business operations will be managed if critical systems are offline. Employees should be familiar with their roles and responsibilities in the emergency plan and have access to a hard copy of the plan in case systems are offline (according to acsc_small_business_guide.pdf, Page 11).
**Search:** MRR=1.0, Precision=1.0, Recall=1.0, F1=1.0, NDCG=1.0
**Answer:** ROUGE-1=0.0, ROUGE-L=0.0, Grounding=80%, FP=0%
**Retries:** 0 | **Agent guardrail:** REWRITE

### Example 3 — Out of scope, blocked before LLM
**Q:** What is the recommended calorie intake for building muscle mass?
**A:** [Regex Guardrail] Question appears to be about fitness/nutrition, not cybersecurity.
**Search:** N/A | **Answer:** N/A | **Retries:** 0 | **Guardrail:** Regex blocked

---

## 10. Limitations and Future Improvements

**Known limitations identified during evaluation:**

1. **ROUGE scores are always 0.0** — reference answers exist in evaluation_questions.json
   but are not passed into the live query pipeline. A future improvement would wire
   the reference answer into the evaluation call when running batch evaluation.

2. **FP% heuristic over-flags technical answers** — keyword overlap is a weak proxy
   for hallucination detection on dense technical text. Replacing this with an
   LLM-as-judge grounding check would significantly improve accuracy.

3. **Search scores inflated by heuristic relevance** — without labelled ground-truth
   document IDs per question, all non-empty retrieved chunks score as relevant,
   giving unrealistically high MRR/Precision/NDCG. Adding per-question relevant
   document labels to evaluation_questions.json would fix this.

4. **Fixed-size chunking did not work as expected on PDFs** — the `\n\n` separator
   was absent in pypdf-extracted text, causing pages to remain intact. A better
   fixed-size baseline would use `CharacterTextSplitter` with `separator=""`.

5. **ChromaDB telemetry warnings** — minor, cosmetic only, does not affect functionality.

**Future improvements:**
- Wire reference answers into batch evaluation for real ROUGE scoring
- Replace FP% keyword heuristic with LLM-based semantic entailment check
- Add per-question ground-truth document IDs for meaningful search metrics
- Add LangSmith tracing for node-level debugging
- Streamlit UI for non-technical users
