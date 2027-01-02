# Support Agent over Real Help Docs

A 100% free, cited customer support agent built with **LangGraph**, **pgvector**, **FastAPI**, **Groq / Ollama**, and **Langfuse**.

**Live Demo:** https://langgraph-support-agent-a3pk.onrender.com/

## The problem
Support teams answer the same product and billing questions every week even though the answers live in public help docs. A wrong answer about billing or account security costs more than a slow one, so an agent must cite real sources, look up orders when needed, and hand off to a human whenever it isn't confident.

## What I built
```
User -> FastAPI (/chat) -> LangGraph Agent
                              ├── search_docs   (pgvector + Postgres FTS hybrid search)
                              ├── lookup_order  (seeded Postgres orders table)
                              └── hand_off      (creates support ticket on low confidence / sensitive topics)
```

- **Ingestion (`src/ingest.py`):** Politely crawls public help docs (`docs.astral.sh/uv/` by default, respecting `robots.txt`), chunks by Markdown heading with section paths, embeds locally with `BAAI/bge-small-en-v1.5`, and stores vectors + `tsvector` in Postgres.
- **Agent (`src/agent.py`):** LangGraph state machine with a step limit, three typed tools (`search_docs`, `lookup_order`, `hand_off`), and strict citation enforcement.
- **Evals (`evals/run_eval.py`):** 100-question eval suite measuring Retrieval@5, Routing Accuracy, and p50/p95 latency across `vector` vs. `hybrid` search.

## Results
| Metric | Vector-Only | Hybrid (Vector + FTS) |
| :--- | :--- | :--- |
| Retrieval@5 (100 qns) | **61.3%** (49/80) | **62.5%** (50/80) |
| Routing Accuracy (`--limit 20`) | _Run `--mode vector --limit 20`_ | **60.0%** (12/20) |
| Latency (p50 / p95, `--limit 20`) | _Run `--mode vector --limit 20`_ | **18.3s / 39.6s** |

## Decisions and tradeoffs
- **100% free stack:** Uses Groq's free tier (`openai/gpt-oss-20b`) for fast cloud inference (with an `LLM_PROVIDER` switch for local Ollama or Gemini) and `bge-small-en-v1.5` for local CPU embeddings.
- **Hand off over guessing:** Any doc answer without a valid `[chunk_id]` citation or matching sensitive topics automatically creates a human hand-off ticket.
- **Hybrid RRF search:** Combines `pgvector` cosine similarity with Postgres `tsvector` full-text search for exact CLI flag and keyword matching.

## Run it (Local)
```bash
git clone <your-repo-url> && cd langgraph-support-agent
cp .env.example .env   # set LLM_PROVIDER=groq (+ GROQ_API_KEY) or use local Ollama
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
docker compose up -d db
python -m src.ingest
uvicorn src.main:app --reload
```

### Test & Eval
```bash
ruff check src tests evals
pytest tests/
python -m evals.run_eval --mode hybrid --limit 20
```

## Deploy to Production ($0)
- **Database:** Create a free PostgreSQL database on [Render](https://render.com) (with `pgvector` enabled) and run `DATABASE_URL="<render-external-db-url>" python -m src.ingest` once.
- **App:** Deploy on [Render](https://render.com) (Free Web Service) with start command `uvicorn src.main:app --host 0.0.0.0 --port $PORT` and env vars `DATABASE_URL`, `LLM_PROVIDER=groq`, `GROQ_API_KEY`, `GROQ_MODEL=openai/gpt-oss-20b`.

## What's next
- Nightly incremental re-crawling that only re-embeds changed pages.
- Red-team eval set testing prompt injection and cross-customer order isolation.

## 30-second pitch
"Support teams waste hours answering repetitive questions that already exist in their help docs. I built a support agent over `uv`'s public docs using LangGraph, pgvector, and FastAPI that answers with clickable citations, looks up orders, and hands off to a human when confidence is low. The main tradeoff was enforcing strict citation-or-handoff over always answering, because a wrong billing answer costs more than a slower one."

