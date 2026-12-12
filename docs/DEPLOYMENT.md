# Deployment Guide — Self-Hosted Zero-API-Cost & Cloud (Render + Vercel)

## 1. Critical Storage & Memory Considerations

1. **Never rely on ephemeral container filesystems for vectors:** Cloud PaaS containers reset local filesystems on every deploy/restart. Persist `CHROMA_PERSIST_DIRECTORY` (e.g. `/var/data/chroma`) and `HF_HOME` (e.g. `/var/data/hf_cache`) on mounted persistent disks or Docker volumes.
2. **Managed or Containerized PostgreSQL:** Store all relational state (`users`, `documents`, `chat_sessions`, `chat_messages`) in PostgreSQL, never SQLite in production (`Settings.validate_production_safety()` enforces this).
3. **Embedding Model Consistency & Collection Versioning:** Leaving `CHROMA_COLLECTION_NAME=document_chunks` automatically routes local `sentence-transformers/all-MiniLM-L6-v2` (384-d) to `document_chunks_local_all_minilm_l6_v2_384d` so existing collections remain intact.
4. **RAM Requirements for Local AI Mode:**
   - Python backend + CPU PyTorch + `all-MiniLM-L6-v2`: **~510 MB RSS** (single Uvicorn worker; cold load ~40–56s unless warmed up on startup via `WARMUP_LOCAL_MODELS_ON_STARTUP=true`).
   - Ollama (`qwen2.5:3b`): **~2.0–2.5 GB RAM** during active inference.
   - **Important:** Small 512 MB cloud tiers (such as Render Starter) do **not** have enough RAM for local PyTorch + Ollama. Use a **4–8 GB RAM self-hosted VPS/server** for zero-API-cost local AI, or use API providers (`gemini` / `openai`) on 512 MB cloud instances.

---

## 2. Self-Hosted Zero-API-Cost Deployment (VPS / Docker Compose)

Recommended architecture for $0/month LLM and embedding API costs:
- **Host:** 4–8 GB RAM, 2–4 vCPU Linux VPS with Docker + Docker Compose and Caddy/Nginx TLS reverse proxy.
- **Ollama:** Installed on host bound strictly to localhost (`127.0.0.1:11434`), never exposed publicly, with `ollama pull qwen2.5:3b`.
- **Backend + PostgreSQL:** Run via `docker compose up -d` using a **single Uvicorn worker** (avoids duplicating the ~465 MB PyTorch RSS footprint and avoids ChromaDB local HNSW file lock contention). `docker-compose.yml` mounts persistent `postgres_data`, `chroma_data`, and `hf_cache` volumes and configures `host.docker.internal` to reach host Ollama.
- **Reverse Proxy & Frontend:** Build `frontend/dist` (`npm run build` with `VITE_API_BASE_URL=https://api.yourdomain.com`) and serve via Caddy/Nginx or Vercel, setting `FRONTEND_ORIGIN=https://yourdomain.com` and `TRUST_PROXY_HEADERS=true` only when sitting behind your trusted proxy that strips/sets `X-Forwarded-For`.

---

## 3. GitHub Repository Setup

```bash
git init
git add .
git status   # Confirm NO .env, *.db, chroma_data/, or node_modules/ are staged
git commit -m "feat: initial Secure RAG Document Intelligence Platform"
git branch -M main
git remote add origin https://github.com/<your-username>/secure-rag-document-intelligence.git
git push -u origin main
```

---

## 4. Cloud Backend Deployment on Render (API Providers)

This repository includes `render.yaml` and `backend/Dockerfile`.

1. In Render Dashboard, choose **New + -> Blueprint** and connect your GitHub repository, OR create a Web Service manually with:
   - **Root Directory:** `backend`
   - **Runtime:** Docker (`backend/Dockerfile`)
   - **Health Check Path:** `/health`
   - **Persistent Disk:** Mount at `/var/data/chroma` (e.g., 5 GB)
2. Attach **Render Managed PostgreSQL** (`DATABASE_URL` is auto-normalized from `postgresql://` to `postgresql+psycopg://`).
3. Configure environment variables on Render:
   - `ENVIRONMENT=production`
   - `TRUST_PROXY_HEADERS=true` (behind Render's load balancer)
   - `JWT_SECRET_KEY=<64-char-random-secret>`
   - `CHROMA_PERSIST_DIRECTORY=/var/data/chroma`
   - `LLM_PROVIDER=gemini` (or `openai`), `LLM_MODEL=gemini-2.5-flash`, `LLM_API_KEY=<key>`
   - `EMBEDDING_PROVIDER=gemini` (or `openai`), `EMBEDDING_MODEL=gemini-embedding-001`, `EMBEDDING_DIMENSIONS=768`, `EMBEDDING_API_KEY=<key>`
   - `FRONTEND_ORIGIN=https://<your-app>.vercel.app`

---

## 5. Frontend Deployment on Vercel

1. Import the repository in Vercel with **Root Directory** set to `frontend`.
2. Framework preset: **Vite** (`npm run build`, output directory `dist`); `frontend/vercel.json` handles SPA rewrites.
3. Set `VITE_API_BASE_URL=https://<your-backend-domain>` and deploy.
4. Set `FRONTEND_ORIGIN` on the backend to your live `https://<your-app>.vercel.app` origin.

---

## 6. Post-Deployment Verification Checklist

1. `GET https://<backend>/health` -> `{"status":"ok","environment":"production"}`
2. `GET https://<backend>/ready` -> `{"status":"ready","database":"ok","vector_store":"ok","llm_status":"ok",...}`
3. Register a user -> upload a multi-page PDF -> verify `completed` status, page count, and chunk count.
4. Ask a question present in the PDF -> confirm grounded answer + accurate page citations.
5. Ask an unrelated question -> confirm `Insufficient evidence in uploaded documents` warning.
6. Register a second user -> confirm zero access to the first user's documents or answers.
