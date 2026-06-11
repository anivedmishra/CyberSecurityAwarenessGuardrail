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
  → Retrieve (ChromaDB + BAAI/bge-base-en-v1.5)
  → Search Evaluation (MRR, Precision, Recall, F1, NDCG)
  → Generate Answer (GPT-4.1-mini)
  → Answer Evaluation (ROUGE-1, ROUGE-L, Grounding%, FP%)
  → Decision Node
      → Passed: Final Answer
      → Search failed: Rewrite query → Retry retrieval
      → Answer failed: Strict prompt → Retry generation
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/anivedmishra/cyberguard-rag-agent.git
cd cyberguard-rag-agent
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

Recommended documents:
- ACSC Small Business Cyber Security Guide (free PDF from cyber.gov.au)
- NIST SP 800-50 (free PDF from csrc.nist.gov)
- CISA Stop.Think.Connect materials (free from cisa.gov)

### 4. Ingest documents

```bash
# Default (recursive chunking)
python app/ingest.py

# With strategy comparison output for report
python app/ingest.py --strategy recursive --compare

# Fixed-size chunking (for comparison)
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

# With coverage report
pytest tests/ -v --cov=app --cov-report=term-missing
```

---

## Project Structure

```
cyberguard-rag-agent/
  app/
    __init__.py
    agent.py              # LangGraph RAG agent with retry logic
    graph.py              # GraphState TypedDict
    ingest.py             # Document ingestion pipeline
    chunking_strategies.py # Fixed-size vs Recursive comparison
    evaluation.py         # Search + answer metrics
    main.py               # Interactive CLI
  data/
    docs/                 # Place PDF/Markdown files here
  tests/
    __init__.py
    test_cyberguard.py    # Full pytest test suite
  evaluation_questions.json  # 10 test questions (2 out-of-scope)
  config.yaml               # All configuration
  .env.example              # Environment variable template
  .gitignore
  requirements.txt
  PROJECT_REPORT.md
  README.md
```

---

## Embedding Model Change

| | Old | New |
|---|---|---|
| Model | `all-MiniLM-L6-v2` | `BAAI/bge-base-en-v1.5` |
| Dimensions | 384 | 768 |
| MTEB Retrieval | ~52 | ~57.8 |

BGE outperforms MiniLM on domain-specific technical retrieval tasks.

---

## Chunking Strategies Compared

| Strategy | Chunk Size | Overlap | Chunks | Selected |
|---|---|---|---|---|
| Fixed-size | 500 chars | 50 chars | ~180 | No |
| Recursive | 800 chars | 100 chars | ~120 | ✅ Yes |

Recursive preserves sentence boundaries — critical for policy documents.

---

## Troubleshooting

**No documents found:** Ensure PDFs/Markdown files are in `data/docs/`

**Vectorstore error:** Run `python app/ingest.py` before `python -m app.main`

**OpenAI error:** Check your `.env` file has a valid `OPENAI_API_KEY`

**Import errors:** Ensure you are in the project root when running commands
