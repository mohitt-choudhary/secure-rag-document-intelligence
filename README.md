# Secure RAG Document Intelligence Platform

A production-oriented, multi-tenant **Retrieval-Augmented Generation (RAG)** web application that allows authenticated users to upload PDF documents, index page-level vector embeddings in ChromaDB, persist metadata and conversation history in PostgreSQL, and ask natural-language questions answered strictly from grounded document evidence with verifiable page citations.

---

## Problem Statement

Generic LLM chat interfaces hallucinate facts, mix tenant data when improperly isolated, and cannot reliably cite exact page sources from private PDFs. Moreover, naive RAG pipelines are vulnerable to indirect prompt injection embedded inside uploaded documents and insecure direct object reference (IDOR) flaws across API and vector boundaries.

**Secure RAG Document Intelligence Platform** solves this with defense-in-depth across authentication, PDF validation, metadata-filtered vector retrieval, untrusted-context isolation, and strict citation verification.

---

## Key Features

- **JWT Authentication & Ownership Isolation:** Secure `bcrypt` password hashing (SHA-256 pre-hashed to prevent 72-byte truncation), `PyJWT` access tokens, and user-scoped repository & vector queries.
- **Hardened PDF Ingestion Pipeline:** Extension, MIME, magic-byte (`%PDF-`), size-limit, encrypted-PDF, empty-PDF, and scanned/OCR-needed checks via PyMuPDF (`pymupdf`), plus SHA-256 per-user deduplication.
- **Sentence-Aware Page-Preserving Chunking:** Configurable chunk size and overlap preserving `user_id`, `document_id`, `document_name`, `page_number`, and `chunk_index`.
- **Provider Abstractions:** Clean interfaces for **Local Ollama** (`qwen2.5:3b` via `/api/chat`), **Local Sentence Transformers** (`sentence-transformers/all-MiniLM-L6-v2`, 384-d), **Gemini** (`google-genai`), **OpenAI** (`openai`), and deterministic offline **Mock** providers—with zero paid API calls required in local mode.
- **Persistent Vector Storage (ChromaDB):** Cosine-similarity retrieval strictly filtered by `user_id` (and optional `document_id`) with clean deletion when documents are removed.
- **Grounded Answers & Prompt-Injection Defense:** Untrusted document excerpts are sanitized and wrapped inside XML boundaries, direct exfiltration attempts are blocked, and every returned citation (`document_id`, `document_name`, `page_number`) is verified against the actual retrieved chunks.
- **Full-Stack SaaS Dashboard:** Responsive React + TypeScript + Tailwind CSS UI featuring Landing, Auth, KPI Dashboard, Drag-and-Drop PDF Upload, Searchable Library, Document Details, AI Chat with Source Citation Cards, Chat History, and Platform Readiness Settings.

---

## Architecture Diagram

```
+-----------------------+         HTTPS / JWT         +-----------------------------+
|  React + Vite + TS    | <-------------------------> |       FastAPI Backend       |
|  Tailwind CSS UI      |                             |  Routes / Validation / Auth |
+-----------------------+                             +--------------+--------------+
                                                                     |
                           +-----------------------------------------+-----------------------------------------+
                           |                                         |                                         |
                           v                                         v                                         v
            +------------------------------+        +--------------------------------+        +----------------------------+
            |   Security & Guardrails      |        |   Ingestion & RAG Pipeline     |        |   AI Provider Layer        |
            |  - bcrypt + PyJWT            |        |  - PyMuPDF page extractor      |        |  - Ollama (qwen2.5:3b)     |
            |  - Magic-byte PDF checks     |        |  - SentenceAwareChunker        |        |  - Local MiniLM-L6-v2 384d |
            |  - Prompt-injection guard    |        |  - ChromaDB user-scoped query  |        |  - Gemini / OpenAI / Mock  |
            |  - Citation ground verifier  |        |  - Versioned collection safety |        |  - Retries + Dim checks    |
            +--------------+---------------+        +---------------+----------------+        +----------------------------+
                           |                                        |
                           v                                        v
            +------------------------------+        +--------------------------------+
            |         PostgreSQL           |        |           ChromaDB             |
            |  users, documents,           |        |  PersistentClient              |
            |  chat_sessions, chat_messages|        |  Model-Versioned Collections   |
            +------------------------------+        +--------------------------------+
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for deep dives.

---

## Technology Stack

- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, React Router, Lucide Icons, Vitest + Testing Library
- **Backend:** Python 3.13, FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic, PyJWT, bcrypt, PyMuPDF
- **AI & Vector Store:** Ollama (`qwen2.5:3b`), Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`, CPU PyTorch), Google GenAI (`google-genai`), OpenAI (`openai`), ChromaDB (`chromadb`)
- **Database:** PostgreSQL 16 (production / Docker) & SQLite (isolated fast test runs)
- **Deployment:** Docker Compose (local full-stack), Render (FastAPI + Persistent Disk + Managed PostgreSQL), Vercel (React SPA)

---

## RAG Pipeline Overview

1. **Upload & Validation:** Validates size limit, `.pdf` extension, MIME type, and `%PDF-` magic header; computes SHA-256 hash to prevent duplicate indexing.
2. **Page-Level Extraction:** PyMuPDF extracts and normalizes text per 1-based page number, rejecting encrypted or scanned/image-only PDFs with an explicit OCR-required status.
3. **Chunking:** `SentenceAwareChunker` builds overlapping chunks respecting paragraph/sentence boundaries and attaches `user_id`, `document_id`, `document_name`, `page_number`, and `chunk_index`.
4. **Embedding & Storage:** Batched embeddings are dimension-validated and persisted in ChromaDB. On failure, partial vectors are cleaned up and the document is marked `failed`.
5. **User-Scoped Retrieval:** User questions are embedded with the same model and queried against ChromaDB with `{"user_id": {"$eq": user_id}}` (plus `document_id` when scoped).
6. **Grounded Generation & Verification:** Retrieved chunks are sanitized, placed inside `<untrusted_document_excerpts>`, and sent to the LLM requesting structured JSON. The backend validates all citations against retrieved chunks and flags `insufficient_context` if evidence is missing.

---

## Database Design

Normalized schema managed by Alembic (`backend/alembic/versions/`):
- `users`: `id`, `email` (unique), `full_name`, `hashed_password`, `is_active`, timestamps
- `documents`: `id`, `user_id` (FK), `original_filename`, `stored_filename`, `content_hash`, `mime_type`, `file_size`, `page_count`, `chunk_count`, `status` (`uploaded` | `processing` | `completed` | `failed`), `error_message`, `embedding_provider`, `embedding_model`, `embedding_dimensions`, timestamps
- `chat_sessions`: `id`, `user_id` (FK), `document_id` (nullable FK), `title`, timestamps
- `chat_messages`: `id`, `session_id` (FK), `role` (`user` | `assistant`), `content`, `sources_json`, `insufficient_context`, `created_at`

---

## API Overview

| Group | Method & Path | Description |
|---|---|---|
| Auth | `POST /api/auth/register` | Register account & issue JWT |
| Auth | `POST /api/auth/login` | Authenticate & issue JWT |
| Auth | `GET /api/auth/me` | Fetch current authenticated user |
| Documents | `POST /api/documents/upload` | Validate, extract, chunk & index PDF |
| Documents | `GET /api/documents` | List user documents + dashboard stats |
| Documents | `GET /api/documents/{document_id}` | Get user-owned document details |
| Documents | `GET /api/documents/{document_id}/status` | Get ingestion status & error details |
| Documents | `DELETE /api/documents/{document_id}` | Delete document + ChromaDB vectors |
| Chat | `POST /api/chat/sessions` | Create chat session |
| Chat | `GET /api/chat/sessions` | List user chat sessions |
| Chat | `GET /api/chat/sessions/{session_id}` | Get session & message history |
| Chat | `POST /api/chat/sessions/{session_id}/messages` | Ask question & get grounded response |
| Chat | `DELETE /api/chat/sessions/{session_id}` | Delete user-owned chat session |
| System | `GET /health` | Process liveness check |
| System | `GET /ready` | Database & ChromaDB readiness probe |

---

## Local Development Setup

### 1. Configure Environment
Copy `.env.example` to `backend/.env`:
```bash
cp .env.example backend/.env
```
- **Free Local AI Mode (Zero Paid API Calls):**
  1. Install [Ollama](https://ollama.com/) and pull the default model:
     ```bash
     ollama pull qwen2.5:3b
     ollama serve   # or ensure the Ollama background service is running at http://127.0.0.1:11434
     ```
  2. Set `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://127.0.0.1:11434`, `OLLAMA_MODEL=qwen2.5:3b`, `EMBEDDING_PROVIDER=local`, `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`, `EMBEDDING_DIMENSIONS=384`.
  3. On first startup/query, `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) downloads once into your HuggingFace cache (`HF_HOME`). ChromaDB automatically stores 384-d vectors in a versioned collection (`document_chunks_local_all_minilm_l6_v2_384d`) so existing collections are preserved.
- **Offline Mock Mode (CI / Unit Tests):** Set `LLM_PROVIDER=mock` and `EMBEDDING_PROVIDER=mock`.
- **Cloud API Mode (Optional):** Set `LLM_PROVIDER=gemini` or `openai` and `EMBEDDING_PROVIDER=gemini` or `openai` with valid API keys.

### 2. Run Backend (Local Python Virtualenv)
```bash
cd backend
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

### 3. Run Frontend
```bash
cd frontend
npm install
# Optional: set VITE_API_BASE_URL=http://localhost:8000 in frontend/.env
npm run dev
```
Open `http://localhost:5173`.

### 4. Or Run Backend + PostgreSQL via Docker Compose
```bash
docker compose up --build
```

---

## Testing Instructions

### Backend Tests (Unit, Integration, Security)
```bash
cd backend
python -m pytest -v
```
To run optional live Gemini provider connectivity tests:
```bash
RUN_LIVE_PROVIDER_TESTS=1 GEMINI_API_KEY=your_key python -m pytest tests/integration/test_live_providers.py -v
```

### Frontend Tests & Production Build
```bash
cd frontend
npm run test
npm run build
```

---

## Deployment

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for full GitHub, Render (FastAPI + Persistent Disk + Managed PostgreSQL), and Vercel (React SPA) deployment instructions and platform storage notes.

---

## Screenshots

- *Landing Page & Auth* — Clean dark hero landing and validation-guarded login/register flows.
- *Dashboard & Document Library* — Live document processing counts, searchable table, status badges, and error inspection.
- *Grounded AI Chat* — Multi-turn session chat with document scope selector, insufficient-evidence warning badge, and clickable page citations.

---

## Known Limitations & Future Improvements

- **OCR for Scanned PDFs:** Image-only/scanned PDFs are intentionally rejected with an `OCR required` failure status; integrating Tesseract or cloud document OCR is a natural next step.
- **Background Worker Queue:** Ingestion runs synchronously per request (ideal up to ~10 MB PDFs without unnecessary queue infrastructure); large batch uploads can be moved to Celery/RQ workers if needed.
- **Hybrid Search & Reranking:** Adding BM25 lexical scoring + cross-encoder reranking alongside ChromaDB dense retrieval can further improve precision on exact IDs and tables.
- **Multi-Modal / Table Extraction:** Enhancing PyMuPDF extraction with structured table markdown formatting for financial statements.

---

## License

MIT License — see [LICENSE](LICENSE).
