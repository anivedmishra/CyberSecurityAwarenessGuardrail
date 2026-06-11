# 🛡️ CyberGuard — Cybersecurity Awareness RAG Agent

A LangGraph-powered Retrieval-Augmented Generation agent that answers
cybersecurity awareness questions from a curated knowledge base.
Built for the Agentic AI Course — Assignment 2.

**Student:** Anived Mishra
**Use Case:** Cybersecurity Awareness Assistant

---

## Architecture

```
User Question
  → Regex Guardrail      (PII, injections, off-topic patterns)
  → NLP Guardrail        (keyword/intent topic scoring)
  → Retrieve             (ChromaDB + BAAI/bge-base-en-v1.5)
  → Search Evaluation    (MRR, Precision, Recall, F1, NDCG)
  → Generate Answer      (GPT-4.1-mini)
  → Agent Guardrail      (LLM reviews, rewrites or blocks answer)
  → Answer Evaluation    (ROUGE-1, ROUGE-L, Grounding%, FP%)
  → Decision Node
      → Passed:          Final Answer
      → Search failed:   Rewrite query → Retry retrieval
      → Answer failed:   Strict prompt → Retry generation
      → Guardrail block: Refusal message returned
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/anivedmishra/CyberSecurityAwarenessGuardrail.git
cd CyberSecurityAwarenessGuardrail
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Add documents

Place your cybersecurity PDF or Markdown files in `data/docs/`.

Documents used in this project:
- ACSC Small Business Cyber Security Guide (cyber.gov.au)
- NIST SP 800-50 (csrc.nist.gov)
- ENISA Cybersecurity Guide for SMEs (enisa.europa.eu)

### 4. Ingest documents

```bash
# Default (recursive chunking)
python app/ingest.py

# With chunking strategy comparison printed
python app/ingest.py --strategy recursive --compare

# Fixed-size chunking (for comparison only)
python app/ingest.py --strategy fixed
```

### 5. Run the agent

```bash
python -m app.main
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
CyberSecurityAwarenessGuardrail/
  app/
    __init__.py
    agent.py                # LangGraph RAG agent with retry logic and guardrails
    graph.py                # GraphState TypedDict
    ingest.py               # Document ingestion pipeline
    chunking_strategies.py  # Fixed-size vs Recursive comparison
    evaluation.py           # Search + answer metrics
    guardrails.py           # Regex, NLP and Agent guardrails
    main.py                 # Interactive CLI
  data/
    docs/                   # PDF/Markdown knowledge base files
  tests/
    __init__.py
    test_cyberguard.py      # pytest test suite (21 tests)
  evaluation_questions.json # 10 test questions (2 out-of-scope)
  config.yaml               # All configuration and thresholds
  .env.example              # Environment variable template
  .gitignore
  requirements.txt
  PROJECT_REPORT.md
  README.md
```

---

## Guardrails

Three guardrail types are implemented:

| Type | Implementation | When it runs |
|---|---|---|
| Regex (Metal detector) | Pattern matching — PII, injections, off-topic | Before any LLM call |
| NLP (Security guard) | Keyword/intent scoring | After regex, before retrieval |
| Agent (Supervising doctor) | LLM reviews and rewrites answer | After generation |

---

## Embedding Model Change

| | Old | New |
|---|---|---|
| Model | `all-MiniLM-L6-v2` | `BAAI/bge-base-en-v1.5` |
| Dimensions | 384 | 768 |
| MTEB Retrieval | ~52 | ~57.8 |

---

## Chunking Strategies Compared

| Strategy | Chunk Size | Overlap | Chunks produced | Selected |
|---|---|---|---|---|
| Fixed-size | 500 chars | 50 chars | 240 | No |
| Recursive | 800 chars | 100 chars | 1084 | ✅ Yes |

Fixed-size produced one chunk per page (avg 2935 chars) due to missing `\n\n` separators in PDF-extracted text. Recursive correctly broke content into coherent 673-char average chunks.

---

## Troubleshooting

**No documents found:** Ensure PDFs are in `data/docs/`

**Vectorstore error:** Run `python app/ingest.py` before `python -m app.main`

**OpenAI error:** Check your `.env` file has a valid `OPENAI_API_KEY`

**Import errors:** Run commands from the project root directory
