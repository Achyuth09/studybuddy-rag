# StudyBuddy — Chat With Your PDFs, With Citations

Upload a PDF, ask questions in plain language, and get answers grounded in
your documents — every claim traceable to a page, table, or image.

<!-- TODO before publishing: add a screenshot or short GIF of the chat UI here. -->
<!-- TODO before publishing: add the live demo link here if the Render deploy is public. -->

**Eval snapshot (12 labelled cases):** Recall@5 **12/12** · Groundedness
**12/12** · Guardrails **12/12**. Full results and methodology in
[METRICS.md](METRICS.md).

## Why I built this

Most "chat with your PDF" demos break on real documents: tables get shredded,
figures are ignored, and answers arrive with no way to check them. StudyBuddy
treats tables and images as first-class retrieval units, cites the exact page
behind every answer, and abstains when the documents do not support an answer
instead of guessing.

## How it works

```text
extract → chunk → store → hybrid search → re-rank → answer
                                      ↓
                                    evals
```

| Stage | Module | Job |
| --- | --- | --- |
| Extract | `rag_pipeline.extract` | Read source files into documents (text + tables + images) |
| Chunk | `rag_pipeline.chunk` | Split documents into retrieval units |
| Store | `rag_pipeline.store` | Persist chunks for dense and lexical lookup |
| Retrieve | `rag_pipeline.retrieve` | Hybrid search over the store |
| Answer | `rag_pipeline.answer` | Answer from the retrieved chunks, with citations |
| Evals | `rag_pipeline.evals` | Score retrieval and answers on labelled cases |

`rag_pipeline.pipeline` is the only place that calls these stages in order.

### Ingestion

- **Tables** (pdfplumber) become one Markdown chunk each (`kind=table`, never split).
- **Images** (PyMuPDF) are saved as PNGs, then embedded using PDF caption + OCR text (`kind=image`).
- **Plain text** is chunked 500/50, never across headings or page boundaries.
- Uploads are capped at 12 MB and checked by file content, not just extension.
- Replacing a file keeps the previous ready copy until the new ingest succeeds.

### Retrieval

- MiniLM embeddings in **2 FAISS HNSW shards** locally (`hash(doc_id) % 2`,
  IndexHNSWFlat + inner product), or **Pinecone** in cloud mode.
- **Hybrid search:** dense vectors + BM25 → top 50 candidates.
- **Re-ranking:** cross-encoder `ms-marco-MiniLM-L-6-v2` → final top 5.
- **Semantic cache:** SQLite locally, per-user in cloud mode; cosine ≥ 0.90 on
  the question embedding returns a cached answer (`source=cache`).

### Answering

- Answers prefer Gemini, then OpenAI / OpenRouter / Anthropic (keys in `.env`,
  which is gitignored).
- Citations look like `[notes.pdf - p.7 - TABLE]` / `[notes.pdf - p.7 - IMAGE]`.
- Guardrails score citations, false abstention, `max_lines`,
  `answer_must_include`, and `expect_abstain` — the system is expected to say
  "not in the documents" when that is the truth.

## Web app

```bash
python -m rag_pipeline serve   # http://127.0.0.1:8000
```

- Sign in with **Google** (set `GOOGLE_CLIENT_ID` + a long random
  `SESSION_SECRET` in `.env`) or **Continue as guest**.
- Each guest session gets a private library (`guest_<id>`).
- Chat UI: attach a PDF in chat, ask, optional tag filter. Auto-tags on ingest.
- Library shows `processing` / `failed` while ingest runs.
- Requests log `X-Request-ID` and stage timings.

## Storage modes

Local mode keeps FAISS under `data/users/` (dev/tests). Cloud mode
(`STUDYBUDDY_STORAGE=cloud`) needs no local FAISS:

| Store | Holds |
| --- | --- |
| **Postgres** (`DATABASE_URL`) | users, documents, chunk text + tags |
| **S3 / R2** (`S3_*`) | raw PDFs + extracted images |
| **Pinecone** (`PINECONE_*`) | embeddings; namespace = user_id |

Cloud ingest: upload → S3 → extract/chunk → Postgres rows → MiniLM embed →
Pinecone upsert. Cloud ask: per-user semantic cache → embed query → Pinecone
dense + Postgres BM25 hybrid → re-rank → LLM.

### Fitting into Render's 512MB free tier

Embeddings use **ONNX MiniLM (no PyTorch)**, PDF ingest is shrunk to cut peak
RAM, and OCR/cross-encoder work is skipped where it would blow the budget.
Build command: `bash render-build.sh`. Start: `python -m rag_pipeline serve`
(binds `PORT`).

## Quick start

Requires Python ≥3.10, <3.14. Copy `.env.example` to `.env` and add your keys.

macOS / Linux:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e .
python -m rag_pipeline ingest --source "data/raw" --index "data/index"
python -m rag_pipeline search "What is MORTIS?"
python -m rag_pipeline ask "What is MORTIS?"
python -m rag_pipeline eval
python -m rag_pipeline serve
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python -m rag_pipeline ingest --source "data/raw" --index "data/index"
.\.venv\Scripts\python -m rag_pipeline ask "What is MORTIS?"
.\.venv\Scripts\python -m rag_pipeline serve
```

Incremental local ingest:

```bash
python -m rag_pipeline ingest --source path/to/file.pdf --index data/index --incremental
```

## Evals

One suite per index — do not mix libraries:

- MORTIS paper: `data/index_mortis` + `evals/cases/mortis` (default `eval`)
- Uploaded resume library: `data/index` + `evals/cases/resume`

```bash
python -m rag_pipeline eval
python -m rag_pipeline eval --answers
python -m rag_pipeline eval --index data/index --cases evals/cases/resume --metrics METRICS_resume.md
```

Current headline run: 12 cases, Recall@5 12/12, groundedness 12/12,
guardrails 12/12. The honest weak spot is answer latency (p95 ≈ 52.6s in that
run, dominated by the LLM call); expanding the case set and splitting
retrieval vs answer latency are next. See [METRICS.md](METRICS.md).

## Tests

```bash
python -m unittest
```

Coverage includes BM25/lexical search, FAISS sharding, re-ranking, semantic
and cloud cache, incremental ingest and recovery, multimodal extraction,
guardrails, security, tags, library status, observability, and the web app.

## Project structure

```text
src/rag_pipeline/    package (extract, chunk, store, retrieve, answer, evals, web, cloud)
data/raw/            source documents
data/index/          built store
evals/cases/         labelled questions
tests/               unit and structure checks
```

## Roadmap

- Expand evals beyond 12 cases and report retrieval-only latency separately.
- Screenshot/GIF and a public demo link in this README.
- CI on every push.

## Licence

<!-- TODO: choose a licence (e.g. MIT) and add a LICENSE file. -->
