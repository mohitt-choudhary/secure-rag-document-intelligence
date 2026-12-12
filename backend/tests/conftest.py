from collections.abc import Generator
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import pymupdf
import pytest
from sqlalchemy.orm import Session, sessionmaker

from app.api.dependencies import (
    get_embedding_provider,
    get_llm_provider,
    get_vector_store,
)
from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.session import build_engine, get_db
from app.main import create_app
from app.providers.embedding_providers import DeterministicMockEmbeddingProvider
from app.providers.llm_providers import MockLLMProvider
from app.rag.vector_store import ChromaVectorStore
from app.security.rate_limit import rate_limiter


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a real multi-page PDF document in memory with selectable text."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def make_scanned_pdf_bytes() -> bytes:
    """Create a PDF containing vector drawings/blank pages and zero extractable text."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 200, 200), color=(0, 0, 0), width=2)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        jwt_secret_key="test-jwt-secret-key-that-is-at-least-32-chars",
        llm_provider="mock",
        embedding_provider="mock",
        embedding_dimensions=128,
        chroma_persist_directory=str(tmp_path / "chroma_test"),
        chroma_collection_name="test_document_chunks",
        upload_temp_dir=str(tmp_path / "uploads_test"),
        max_upload_size=2 * 1024 * 1024,
        chunk_size=300,
        chunk_overlap=50,
        rag_top_k=4,
        rag_similarity_threshold=0.05,
    )


@pytest.fixture()
def db_session_factory(test_settings: Settings) -> Generator[sessionmaker[Session], None, None]:
    engine = build_engine(test_settings.database_url)
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    yield factory
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture()
def vector_store(test_settings: Settings) -> Generator[ChromaVectorStore, None, None]:
    store = ChromaVectorStore(
        persist_directory=test_settings.chroma_persist_directory,
        collection_name=test_settings.chroma_collection_name,
    )
    yield store
    del store
    shutil.rmtree(test_settings.chroma_persist_directory, ignore_errors=True)


@pytest.fixture()
def client(
    test_settings: Settings,
    db_session_factory: sessionmaker[Session],
    vector_store: ChromaVectorStore,
) -> Generator[TestClient, None, None]:
    app = create_app()
    mock_embedder = DeterministicMockEmbeddingProvider(dimensions=test_settings.embedding_dimensions)
    mock_llm = MockLLMProvider()

    def override_get_db() -> Generator[Session, None, None]:
        db = db_session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_embedding_provider] = lambda: mock_embedder
    app.dependency_overrides[get_llm_provider] = lambda: mock_llm
    rate_limiter.reset()

    with TestClient(app) as test_client:
        yield test_client
    rate_limiter.reset()


def register_user(
    client: TestClient,
    *,
    email: str = "alice@example.com",
    full_name: str = "Alice Engineer",
    password: str = "StrongPass123!",
) -> tuple[str, dict]:
    resp = client.post(
        "/api/auth/register",
        json={"email": email, "full_name": full_name, "password": password},
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    return data["access_token"], data["user"]
