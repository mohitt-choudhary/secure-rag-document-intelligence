import os
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import sessionmaker

from app.api.dependencies import (
    get_embedding_provider,
    get_llm_provider,
    get_vector_store,
)
from app.core.config import Settings, get_settings
from app.db.session import build_engine, get_db
from app.main import create_app
from app.providers.embedding_providers import DeterministicMockEmbeddingProvider
from app.providers.llm_providers import MockLLMProvider
from app.rag.vector_store import ChromaVectorStore
from app.security.rate_limit import rate_limiter
from tests.conftest import make_pdf_bytes

RUN_PG = os.getenv("RUN_POSTGRES_TESTS") == "1"
PG_URL = os.getenv(
    "TEST_POSTGRES_URL",
    "postgresql://postgres:postgres_dev_password@localhost:5432/secure_rag",
)


@pytest.mark.skipif(
    not RUN_PG,
    reason="Set RUN_POSTGRES_TESTS=1 to run integration tests against live PostgreSQL",
)
def test_live_postgresql_crud_ready_and_cleanup(tmp_path: Path) -> None:
    settings = Settings(
        environment="development",
        database_url=PG_URL,
        jwt_secret_key="live-postgres-integration-test-secret-32-chars",
        llm_provider="mock",
        embedding_provider="mock",
        embedding_dimensions=128,
        chroma_persist_directory=str(tmp_path / "chroma_pg"),
        chroma_collection_name="pg_verify_chunks",
        chunk_size=300,
        chunk_overlap=50,
        rag_top_k=4,
        rag_similarity_threshold=0.05,
    )
    assert settings.database_url.startswith("postgresql+psycopg://")

    engine = build_engine(settings.database_url)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    store = ChromaVectorStore(
        persist_directory=settings.chroma_persist_directory,
        collection_name=settings.chroma_collection_name,
    )
    embedder = DeterministicMockEmbeddingProvider(dimensions=settings.embedding_dimensions)
    llm = MockLLMProvider()

    def override_db():
        db = factory()
        try:
            yield db
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    # Clear cached get_engine/get_settings dependency behavior cleanly
    get_settings.cache_clear()
    os.environ["DATABASE_URL"] = settings.database_url

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_embedding_provider] = lambda: embedder
    app.dependency_overrides[get_llm_provider] = lambda: llm
    rate_limiter.reset()

    unique_email = f"pgtest_{uuid.uuid4().hex[:8]}@example.com"
    with TestClient(app) as client:
        # 1. Verify /ready reports database: ok against real PostgreSQL
        ready = client.get("/ready")
        assert ready.status_code == 200, ready.text
        assert ready.json()["database"] == "ok"
        assert ready.json()["vector_store"] == "ok"

        # 2. Register & login
        reg = client.post(
            "/api/auth/register",
            json={"email": unique_email, "full_name": "Postgres Tester", "password": "StrongPass123!"},
        )
        assert reg.status_code == 201, reg.text
        token = reg.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        login = client.post(
            "/api/auth/login",
            json={"email": unique_email, "password": "StrongPass123!"},
        )
        assert login.status_code == 200

        # 3. Upload PDF & verify document persistence
        pdf_bytes = make_pdf_bytes(
            ["PostgreSQL durability test document: ACID compliance guarantees safe commits."]
        )
        up = client.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("pg_acid.pdf", pdf_bytes, "application/pdf")},
        )
        assert up.status_code == 201, up.text
        doc_id = up.json()["id"]
        assert up.json()["status"] == "completed"

        # 4. Create chat session & send message
        sess_id = client.post(
            "/api/chat/sessions",
            headers=headers,
            json={"title": "PG Verify Chat", "document_id": doc_id},
        ).json()["id"]

        msg = client.post(
            f"/api/chat/sessions/{sess_id}/messages",
            headers=headers,
            json={"content": "What does ACID compliance guarantee?"},
        )
        assert msg.status_code == 200, msg.text
        assert msg.json()["assistant_message"]["insufficient_context"] is False
        assert msg.json()["assistant_message"]["sources"][0]["document_id"] == doc_id

        # 5. Delete document & verify DB + vector cleanup
        del_doc = client.delete(f"/api/documents/{doc_id}", headers=headers)
        assert del_doc.status_code == 204
        assert client.get(f"/api/documents/{doc_id}", headers=headers).status_code == 404

        del_sess = client.delete(f"/api/chat/sessions/{sess_id}", headers=headers)
        assert del_sess.status_code == 204

    engine.dispose()
    get_settings.cache_clear()
