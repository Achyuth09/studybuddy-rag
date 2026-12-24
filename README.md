# RAG Pipeline

Documents go in. A grounded answer comes out.

```
extract → chunk → store → hybrid search → answer
                              ↓
                            evals
```

| Stage | Module | Job |
| --- | --- | --- |
| Extract | `rag_pipeline.extract` | Read source files into documents |
| Chunk | `rag_pipeline.chunk` | Split documents into retrieval units |
| Store | `rag_pipeline.store` | Persist chunks for dense and lexical lookup |
| Retrieve | `rag_pipeline.retrieve` | Hybrid search over the store |
| Answer | `rag_pipeline.answer` | Answer from the retrieved chunks |
| Evals | `rag_pipeline.evals` | Score retrieval and answers on labeled cases |

`rag_pipeline.pipeline` is the only place that calls these stages in order.

```
src/rag_pipeline/    package
data/raw/            source documents
data/index/          built store
evals/cases/         labeled questions
tests/               structure checks
```

Ingest extracts **text + tables + images**, then embeds searchable text with MiniLM into **2 FAISS HNSW shards**.

- Tables (pdfplumber) → one Markdown chunk each (`kind=table`, never split)
- Images (PyMuPDF) → PNG under `data/images/`, then **PDF caption + OCR** text embedded (`kind=image`)
- Plain text → 500/50 chunks, never across headings or page boundaries
- Vectors → `data/index/shard_0` and `shard_1` (`hash(doc_id) % 2`), IndexHNSWFlat + inner product
- Hybrid search → FAISS dense + **BM25** → top 50 candidates
- Re-rank → **cross-encoder** `ms-marco-MiniLM-L-6-v2` → final top 5
- Semantic cache → SQLite (`data/cache.db`); cosine ≥ 0.90 on question embedding → `source=cache`

Put API keys in `.env` (gitignored). Answer prefers Gemini, then OpenAI/OpenRouter/Anthropic.

```powershell
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python -m rag_pipeline ingest --source "data/raw" --index "data/index"
.\.venv\Scripts\python -m rag_pipeline search "What is MORTIS?"
.\.venv\Scripts\python -m rag_pipeline ask "What is MORTIS?"
.\.venv\Scripts\python -m rag_pipeline eval
.\.venv\Scripts\python -m rag_pipeline eval --answers
.\.venv\Scripts\python -m rag_pipeline eval --index data/index --cases evals/cases/resume --metrics METRICS_resume.md
.\.venv\Scripts\python -m rag_pipeline serve
.\.venv\Scripts\python -m unittest
```

**Web app:** `python -m rag_pipeline serve` → http://127.0.0.1:8000  
- Sign in with **Google** (set `GOOGLE_CLIENT_ID` + a long random `SESSION_SECRET` in `.env`) or **Continue as guest**
- Each guest session gets a private library (`guest_<id>`); uploads are capped at 12 MB and checked by file content, not just extension  
- Chat UI: attach PDF in chat, ask, optional tag filter  
- Auto-tags on ingest  

### Deploy storage (cloud — no local FAISS)

Copy `.env.example` → `.env` and set `STUDYBUDDY_STORAGE=cloud` plus:

| Store | Holds |
|--------|--------|
| **Postgres** (`DATABASE_URL`) | users, documents, chunk **text** + tags |
| **S3 / R2** (`S3_*`) | raw PDFs + extracted images |
| **Pinecone** (`PINECONE_*`) | embeddings; **namespace = user_id** |

Ingest: upload → S3 → extract/chunk → Postgres rows → MiniLM embed → Pinecone upsert. Replacing a file keeps the previous ready copy until the new ingest succeeds.  
Ask: per-user semantic cache → embed query → Pinecone dense + Postgres BM25 hybrid → rerank → LLM. Library shows `processing` / `failed` while ingest runs. Requests log `X-Request-ID` and stage timings.

Render free (512MB): set build command `bash render-build.sh`. Embeddings use ONNX MiniLM (no PyTorch).

Local FAISS under `data/users/` remains available when `STUDYBUDDY_STORAGE=local` (dev/tests).
Render start: `python -m rag_pipeline serve` (binds `PORT`).

CLI local incremental merge:
`python -m rag_pipeline ingest --source path\to\file.pdf --index data\index --incremental`

**Evals (one suite per index):**
- MORTIS paper: `data/index_mortis` + `evals/cases/mortis` (default `eval`)
- Uploaded resume library: `data/index` + `evals/cases/resume`

`--answers` scores guardrails: citations, false abstain, `max_lines`, `answer_must_include`, `expect_abstain`.

Citations look like `[notes.pdf - p.7 - TABLE]` / `[notes.pdf - p.7 - IMAGE]`.
