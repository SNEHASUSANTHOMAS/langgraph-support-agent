# Architecture Decisions & Tradeoffs

1. **100% Free Local-First Stack (`Ollama + Qwen2.5` + `BAAI/bge-small-en-v1.5`)**
   - **Choice:** Local Ollama for LLM inference and `bge-small-en-v1.5` for 384-dim embeddings, with an `LLM_PROVIDER` switch for free-tier cloud APIs (Groq/Gemini).
   - **Tradeoff:** Zero API cost and full privacy locally; slightly higher latency on CPU-only machines.

2. **Heading-Based Chunking + Hybrid Search (Vector + Postgres FTS)**
   - **Choice:** Split Markdown by headings (`h1`–`h4`) preserving section paths, and combine `pgvector` cosine similarity with Postgres `tsvector` using Reciprocal Rank Fusion (RRF).
   - **Tradeoff:** Better exact-keyword recall (e.g. CLI flags, error codes) than vector-only search, at the cost of a slightly more complex SQL query.

3. **Strict Citation-or-Handoff Guardrail**
   - **Choice:** Every documentation answer must cite at least one valid `[chunk_id]` resolved to a real URL; otherwise the agent creates a human hand-off ticket.
   - **Tradeoff:** Higher hand-off rate, but eliminates uncited hallucinations on billing/support questions.

