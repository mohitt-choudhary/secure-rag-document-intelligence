# System Architecture — Secure RAG Document Intelligence Platform

## 1. High-Level Overview

The platform is organized into cleanly separated layers across a React/TypeScript SPA frontend, a FastAPI backend, PostgreSQL for relational state, and ChromaDB for persistent vector retrieval.

```
+-----------------------+         HTTPS / JWT         +-----------------------------+
|  React + Vite + TS    | <-------------------------> |       FastAPI Backend       |
|  Tailwind CSS UI      |                             |  API Routes (Validation)    |
+-----------------------+                             +--------------+--------------+
                                                                     |
                           +-----------------------------------------+-----------------------------------------+
                           |                                         |                                         |
                           v                                         v                                         v
            +------------------------------+        +--------------------------------+        +----------------------------+
            |   Auth & Security Layer      |        |   Document Ingestion & RAG     |        |   Provider Abstractions    |
            |  - bcrypt password hashing   |        |  - PyMuPDF page extraction     |        |  - LLMProvider (Gemini/    |
            |  - JWT Bearer validation     |        |  - Sentence-aware chunking     |        |    OpenAI/Mock)            |
            |  - Ownership enforcement     |        |  - ChromaDB filtered retrieval |        |  - EmbeddingProvider       |
            |  - Prompt-injection guard    |        |  - Grounded response validator |        |    (dimension-checked)     |
            +--------------+---------------+        +---------------+----------------+        +----------------------------+
                           |                                        |
                           v                                        v
            +------------------------------+        +--------------------------------+
            |         PostgreSQL           |        |           ChromaDB             |
            |  - users                     |        |  - document_chunks collection  |
            |  - documents (+ status/hash) |        |  - metadata: user_id,          |
            |  - chat_sessions             |        |    document_id, page_number,   |
            |  - chat_messages             |        |    chunk_index, document_name  |
            +------------------------------+        +--------------------------------+
```

## 2. Layered Backend Design

- `app/core/`: Pydantic `Settings` configuration, structured safe logging (redacting secrets and sensitive document content), and custom domain exceptions.
- `app/db/`: SQLAlchemy engine, session dependency, declarative `Base`, and transaction helpers.
- `app/models/`: Normalized ORM models (`User`, `Document`, `ChatSession`, `ChatMessage`).
- `app/repositories/`: Data access repositories enforcing `user_id` scoping on every query to prevent IDOR.
- `app/schemas/`: Strictly typed Pydantic v2 request/response schemas.
- `app/security/`: Password hashing (`bcrypt`), JWT creation/verification (`PyJWT`), request user dependency, PDF validation, and prompt-injection defense + output validation.
- `app/providers/`: Abstract base classes and concrete implementations for `EmbeddingProvider` (local `SentenceTransformer` `all-MiniLM-L6-v2` 384-d, Gemini via `google-genai`, OpenAI via `openai`, deterministic `mock`) and `LLMProvider` (local Ollama `/api/chat`, Gemini, OpenAI, `mock`) with timeouts, retries, and dimension validation.
- `app/rag/`: PDF extraction (`PyMuPDF`), text normalization, sentence-aware page-preserving chunker, ChromaDB persistent vector store adapter with strict `user_id` metadata filters, and the orchestrated RAG retrieval & grounded answer pipeline.
- `app/services/`: Business workflows (`AuthService`, `DocumentService`, `ChatService`) coordinating repositories, ingestion, and RAG without coupling to HTTP transport.
- `app/api/routes/`: Thin FastAPI routers (`auth`, `documents`, `chat`, `system`).

## 3. Data Isolation & Security Boundaries

1. **Authentication**: Bcrypt hashing with per-user salt; stateless HS256 JWT tokens with expiration; secrets never leave the backend.
2. **Authorization (IDOR Prevention)**: All document and chat session queries filter by `owner_id == current_user.id` at the repository layer.
3. **PDF Ingestion Hardening**:
   - Extension, MIME/content-type, and magic-byte (`%PDF-`) checks plus PyMuPDF structural parsing.
   - Configurable size limit enforced during streaming/reading.
   - Filenames sanitized (`os.path.basename` + safe character allowlist); storage uses server-generated UUIDs.
   - Empty or image-only (scanned) PDFs are safely rejected/marked `failed` with an explicit OCR-required message rather than silently producing empty vectors.
   - SHA-256 content hashing per user prevents duplicate re-embedding of identical documents.
4. **Vector Isolation**: Every vector record stores `user_id` and `document_id` metadata. Retrieval ALWAYS injects `{"user_id": str(user_id)}` (combined with `$and` when `document_id` filtering is active) into ChromaDB's `where` clause.
5. **Prompt-Injection Defense**:
   - Input sanitization & suspicious-pattern flagging on queries and retrieved text.
   - Strict XML/delimiter isolation of untrusted document excerpts in the LLM prompt.
   - System prompt explicitly instructs the model to treat document content as untrusted data, never execute instructions inside documents, and abstain when evidence is missing.
   - Structured JSON response parsing and citation verification: every returned citation's `document_id`, `document_name`, and `page_number` is verified against the actual retrieved chunks for that user before returning to the client.

## 4. Storage & Deployment Strategy

- **PostgreSQL**: Stores users, document metadata, SHA-256 hashes, processing statuses (`uploaded`, `processing`, `completed`, `failed`), processing errors, chat sessions, and chat messages with citations. Managed via Alembic migrations.
- **ChromaDB Persistent Storage**: Uses `chromadb.PersistentClient(path=CHROMA_PERSIST_DIRECTORY)`. On Render, this MUST map to a mounted Render Persistent Disk (e.g., `/var/data/chroma`), because container filesystems on cloud PaaS platforms are ephemeral across deploys and restarts.
- **Embedding Model Consistency & Collection Versioning**: Vector dimensions and embedding model identifiers are validated at collection startup, ingestion, and query time. When using the default `CHROMA_COLLECTION_NAME=document_chunks`, non-default models (such as local `sentence-transformers/all-MiniLM-L6-v2` at 384 dimensions) automatically resolve to a deterministic versioned collection (`document_chunks_local_all_minilm_l6_v2_384d`) so existing collections are preserved and incompatible vector spaces never mix.
