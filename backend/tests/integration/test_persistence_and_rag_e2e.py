from pathlib import Path

from fastapi.testclient import TestClient

from app.api.dependencies import (
    get_embedding_provider,
    get_llm_provider,
    get_vector_store,
)
from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.session import build_engine
from app.main import create_app
from app.providers.embedding_providers import DeterministicMockEmbeddingProvider
from app.providers.llm_providers import MockLLMProvider
from app.rag.vector_store import ChromaVectorStore
from app.security.rate_limit import rate_limiter
from tests.conftest import make_pdf_bytes, register_user


def _build_isolated_client(
    *,
    db_path: Path,
    chroma_dir: Path,
) -> tuple[TestClient, ChromaVectorStore]:
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{db_path}",
        jwt_secret_key="persistent-restart-test-secret-key-32-chars",
        llm_provider="mock",
        embedding_provider="mock",
        embedding_dimensions=128,
        chroma_persist_directory=str(chroma_dir),
        chroma_collection_name="persist_verify_chunks",
        chunk_size=300,
        chunk_overlap=50,
        rag_top_k=4,
        rag_similarity_threshold=0.05,
    )
    engine = build_engine(settings.database_url)
    Base.metadata.create_all(bind=engine)
    store = ChromaVectorStore(
        persist_directory=settings.chroma_persist_directory,
        collection_name=settings.chroma_collection_name,
    )
    embedder = DeterministicMockEmbeddingProvider(dimensions=settings.embedding_dimensions)
    llm = MockLLMProvider()

    from sqlalchemy.orm import sessionmaker

    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

    def override_db():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    from app.db.session import get_db

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_embedding_provider] = lambda: embedder
    app.dependency_overrides[get_llm_provider] = lambda: llm
    rate_limiter.reset()
    return TestClient(app), store


def test_chromadb_and_rag_persist_across_backend_restarts(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.db"
    chroma_dir = tmp_path / "chroma_persist"

    # --- Backend Instance 1: Upload PDFs for User A & User B, verify metadata ---
    client1, store1 = _build_isolated_client(db_path=db_path, chroma_dir=chroma_dir)
    with client1:
        token_a, user_a = register_user(client1, email="persist_a@example.com")
        token_b, _user_b = register_user(client1, email="persist_b@example.com")

        pdf_a = make_pdf_bytes(
            [
                "Page one: Aurora Battery Systems achieved 98.4 percent thermal efficiency.",
                "Page two: Warranty coverage lasts 10 years for commercial installations.",
            ]
        )
        up_a = client1.post(
            "/api/documents/upload",
            headers={"Authorization": f"Bearer {token_a}"},
            files={"file": ("aurora_specs.pdf", pdf_a, "application/pdf")},
        )
        assert up_a.status_code == 201
        doc_a = up_a.json()
        assert doc_a["status"] == "completed"
        assert doc_a["page_count"] == 2
        assert doc_a["chunk_count"] >= 2

        # Inspect persisted Chroma metadata directly
        stored = store1.collection.get(
            where={"document_id": {"$eq": doc_a["id"]}},
            include=["metadatas", "documents"],
        )
        assert len(stored["ids"]) == doc_a["chunk_count"]
        for meta in stored["metadatas"]:
            assert meta["user_id"] == user_a["id"]
            assert meta["document_id"] == doc_a["id"]
            assert meta["document_name"] == "aurora_specs.pdf"
            assert meta["page_number"] in (1, 2)
            assert meta["embedding_model"] == "mock-embedding-v1"
            assert meta["embedding_dimensions"] == 128

    del store1
    del client1

    # --- Backend Instance 2 (Fresh Client & Vector Store): Verify persistence & isolation ---
    client2, store2 = _build_isolated_client(db_path=db_path, chroma_dir=chroma_dir)
    with client2:
        login_a = client2.post(
            "/api/auth/login",
            json={"email": "persist_a@example.com", "password": "StrongPass123!"},
        )
        assert login_a.status_code == 200
        headers_a = {"Authorization": f"Bearer {login_a.json()['access_token']}"}

        login_b = client2.post(
            "/api/auth/login",
            json={"email": "persist_b@example.com", "password": "StrongPass123!"},
        )
        assert login_b.status_code == 200
        headers_b = {"Authorization": f"Bearer {login_b.json()['access_token']}"}

        sess_a = client2.post(
            "/api/chat/sessions",
            headers=headers_a,
            json={"title": "Post-Restart Query"},
        ).json()["id"]

        ans_a = client2.post(
            f"/api/chat/sessions/{sess_a}/messages",
            headers=headers_a,
            json={"content": "What warranty coverage duration is specified for Aurora?"},
        )
        assert ans_a.status_code == 200
        msg_a = ans_a.json()["assistant_message"]
        assert msg_a["insufficient_context"] is False
        assert "10 years" in msg_a["content"]
        assert msg_a["sources"][0]["document_id"] == doc_a["id"]
        assert msg_a["sources"][0]["page_number"] == 2

        # User B must NOT retrieve User A's persisted vectors after restart
        sess_b = client2.post(
            "/api/chat/sessions",
            headers=headers_b,
            json={"title": "Cross-User Check"},
        ).json()["id"]
        ans_b = client2.post(
            f"/api/chat/sessions/{sess_b}/messages",
            headers=headers_b,
            json={"content": "What warranty coverage duration is specified for Aurora?"},
        )
        assert ans_b.status_code == 200
        msg_b = ans_b.json()["assistant_message"]
        assert msg_b["insufficient_context"] is True
        assert msg_b["sources"] == []

        # Delete User A's document and verify Chroma cleanup
        del_resp = client2.delete(f"/api/documents/{doc_a['id']}", headers=headers_a)
        assert del_resp.status_code == 204
        assert store2.count_document_chunks(user_id=user_a["id"], document_id=doc_a["id"]) == 0
