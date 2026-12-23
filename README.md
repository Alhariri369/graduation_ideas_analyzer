# Multilingual Paper Idea Validator

Async **FastAPI** backend for graduation-project proposal management and multilingual semantic duplicate detection (Arabic, English, and 50+ languages).

It combines **Supabase** as the upstream record source, **SQLite + SQLAlchemy 2.0 Async** as a fast local cache, **FAISS** for exact cosine similarity search, pluggable **INT8 ONNX local embeddings** or **Gemini embeddings**, and **Gemini LLM** keyword generation.

## Key Engineering Highlights

- **INT8 ONNX Quantization:** Replaced heavy PyTorch/`sentence-transformers` dependencies with `light-embed` + `onnxruntime` running an INT8-quantized `paraphrase-multilingual-MiniLM-L12-v2` model (`384` dims) to fit within Railway's 1 GB RAM limit. Supports switching to Google Gemini cloud embeddings via `EMBEDDING_PROVIDER=gemini`.
- **Hybrid Sync & Dual-ID Vector Search:** Syncs Supabase records (string UUID `external_id`) in 1,000-row pages into local async SQLite, assigning integer primary keys for `faiss.IndexIDMap2` backed by L2-normalized `IndexFlatIP` cosine search.
- **Load-Tested Concurrency & Observability:** Includes `k6` load tests (`tests/load/`) for 300 concurrent validators and 300-read / 10-write mixed traffic, a memory probe (`tests/load/resource_probe.py`), and live timing/RSS metrics at `/api/v1/metrics/`.
- **Clean Layered Architecture:** Separated endpoints, Pydantic v2 schemas, services, repositories, lazy-initialized DI container, and offline-safe unit tests.
- **Auth scope:** Designed as an internal backend service; authentication middleware is intentionally deferred to the next milestone.

## Architecture

```mermaid
flowchart LR
    Client["Web / Mobile Client"] --> API["FastAPI /api/v1"]
    API --> Services["Services (Paper, Validation, Sync, VectorStore)"]
    Services --> Repo["SQLAlchemy Async Repository"]
    Repo --> SQLite[("SQLite Cache")]
    Services --> FAISS[("FAISS IndexIDMap2")]
    Services --> Emb["INT8 ONNX (Local) or Gemini Embeddings"]
    Services --> LLM["Gemini Keyword Generator"]
    Services --> Supa[("Supabase PostgreSQL")]
```

## API Endpoints (`/api/v1`)

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/papers/` | List cached papers (`limit`, `offset`) |
| `GET` | `/papers/{supabase_id}` | Fetch one paper by Supabase UUID |
| `POST` | `/papers/` | Create paper (auto-generates keywords via Gemini if omitted) and index in FAISS |
| `PATCH` | `/papers/{supabase_id}` | Update paper and rebuild FAISS index |
| `DELETE` | `/papers/{supabase_id}` | Delete paper and rebuild FAISS index |
| `POST` | `/validate/` | Check idea novelty and return similar matches above `SIMILARITY_THRESHOLD` |
| `GET` | `/dashboard/` | Return total cached paper count and FAISS index length |
| `GET` | `/dashboard/index-contents` | Return integer IDs currently stored in FAISS |
| `GET` | `/faiss_sync/sync/status` | Compare SQLite IDs against FAISS IDs |
| `POST` | `/faiss_sync/sync` | Persist in-memory FAISS index to disk |
| `POST` | `/faiss_sync/sync/full` | Incrementally add missing vectors (or rebuild if stale IDs exist) |
| `POST` | `/faiss_sync/sync/full-rebuild` | Wipe and rebuild FAISS index from SQLite |
| `POST` | `/faiss_sync/sync/from-supabase` | Pull upstream rows from Supabase, prune deletions, and rebuild FAISS |
| `GET` | `/metrics/` | Return runtime timings and process RSS metrics |

Interactive OpenAPI docs are available at `/docs`.

## Quick Start

Requires Python `3.12+` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # Windows PowerShell: Copy-Item .env.example .env
uv run fastapi dev app/main.py
```

Open `http://127.0.0.1:8000/docs`.

### Environment Variables

See [`.env.example`](.env.example) for all options. Key settings:

- `SUPABASE_URL`, `SUPABASE_KEY`, `TABLE_NAME` — upstream Supabase source for sync.
- `EMBEDDING_PROVIDER` — `local` (INT8 ONNX, default) or `gemini`.
- `GEMINI_API_KEY` — optional for auto-keywords and required when `EMBEDDING_PROVIDER=gemini`.
- `PREWARM_EMBEDDING_MODEL` — defaults to `false` for fast cold starts; set `true` to fail fast on boot.
- `HF_HUB_OFFLINE=1` — fails fast instead of downloading from Hugging Face when local model files are missing.

## Tests & Load Testing

Run the offline unit and API contract suite:

```bash
uv run pytest -v
```

Run resource probes and `k6` load tests against a live server (see [`tests/load/README.md`](tests/load/README.md)):

```bash
uv run python tests/load/resource_probe.py --max-rss-mb 500
k6 run tests/load/k6_validate_300.js
k6 run tests/load/k6_mixed_300_read_10_write.js
```
