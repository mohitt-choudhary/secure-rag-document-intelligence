import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_embedding_provider, get_llm_provider, get_vector_store
from app.core.config import Settings, get_settings, resolve_chroma_collection_name
from app.core.exceptions import ProviderError
from app.db.base import Base
from app.db.session import build_engine, get_db
from app.main import create_app
from app.providers.embedding_providers import (
    DeterministicMockEmbeddingProvider,
    LocalSentenceTransformerProvider,
)
from app.providers.factory import create_embedding_provider, create_llm_provider
from app.providers.llm_providers import MockLLMProvider, OllamaLLMProvider
from app.rag.chunker import TextChunk
from app.rag.vector_store import ChromaVectorStore
from app.security.rate_limit import rate_limiter
from tests.conftest import make_pdf_bytes, register_user


def test_ollama_provider_success_and_factory() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["model"] == "qwen2.5:3b"
        assert payload["stream"] is False
        assert payload["format"] == "json"
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:3b",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "answer": "Grounded local answer.",
                            "insufficient_context": False,
                            "citations": [],
                        }
                    ),
                },
                "done": True,
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OllamaLLMProvider(
        base_url="http://127.0.0.1:11434",
        model_name="qwen2.5:3b",
        max_retries=0,
        http_client=mock_client,
    )
    raw = provider.generate_json(system_prompt="Rules", user_prompt="Question")
    parsed = json.loads(raw)
    assert parsed["answer"] == "Grounded local answer."

    settings = Settings(llm_provider="ollama", ollama_base_url="http://127.0.0.1:11434", ollama_model="qwen2.5:3b")
    factory_llm = create_llm_provider(settings)
    assert isinstance(factory_llm, OllamaLLMProvider)
    assert factory_llm.model_name == "qwen2.5:3b"


def test_ollama_provider_connection_failure_and_unavailable_model() -> None:
    def fail_connect(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    unreachable_client = httpx.Client(transport=httpx.MockTransport(fail_connect))
    provider = OllamaLLMProvider(
        base_url="http://127.0.0.1:11434",
        model_name="qwen2.5:3b",
        max_retries=0,
        http_client=unreachable_client,
    )
    with pytest.raises(ProviderError, match="ollama_chat"):
        provider.generate_json(system_prompt="Rules", user_prompt="Question")

    def missing_model(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'missing:latest' not found"})

    not_found_client = httpx.Client(transport=httpx.MockTransport(missing_model))
    provider_404 = OllamaLLMProvider(
        base_url="http://127.0.0.1:11434",
        model_name="missing:latest",
        max_retries=0,
        http_client=not_found_client,
    )
    with pytest.raises(ProviderError, match="unavailable"):
        provider_404.generate_json(system_prompt="Rules", user_prompt="Question")


def test_ollama_provider_invalid_json_and_empty_content_handling() -> None:
    def bad_json(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-valid-json", headers={"content-type": "text/plain"})

    bad_client = httpx.Client(transport=httpx.MockTransport(bad_json))
    provider = OllamaLLMProvider(max_retries=0, http_client=bad_client)
    with pytest.raises(ProviderError, match="malformed non-JSON"):
        provider.generate_json(system_prompt="Rules", user_prompt="Question")

    def empty_content(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "   "}})

    empty_client = httpx.Client(transport=httpx.MockTransport(empty_content))
    provider_empty = OllamaLLMProvider(max_retries=0, http_client=empty_client)
    with pytest.raises(ProviderError, match="empty message"):
        provider_empty.generate_json(system_prompt="Rules", user_prompt="Question")


def test_local_embedding_provider_dimension_384_and_normalization() -> None:
    class FakeSentenceTransformer:
        def get_sentence_embedding_dimension(self) -> int:
            return 384

        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
            assert normalize_embeddings is True
            assert show_progress_bar is False
            return [[1.0 / (384**0.5)] * 384 for _ in texts]

    provider = LocalSentenceTransformerProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimensions=384,
        model=FakeSentenceTransformer(),
    )
    doc_vecs = provider.embed_texts(["Document chunk one", "Document chunk two"], task_type="document")
    query_vec = provider.embed_query("Search query")

    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 384
    assert len(query_vec) == 384

    # Settings defaults align cleanly when EMBEDDING_PROVIDER=local
    settings = Settings(embedding_provider="local")
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.embedding_dimensions == 384
    assert isinstance(create_embedding_provider(settings), LocalSentenceTransformerProvider)


def test_embedding_model_mismatch_and_versioned_collection_protection(tmp_path: Path) -> None:
    # Versioned collection separates local 384-d from legacy Gemini 768-d default collection
    legacy = resolve_chroma_collection_name(
        base_name="document_chunks",
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=768,
    )
    local_col = resolve_chroma_collection_name(
        base_name="document_chunks",
        embedding_provider="local",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        embedding_dimensions=384,
    )
    assert legacy == "document_chunks"
    assert local_col != legacy
    assert "384d" in local_col

    # Same collection name refuses incompatible embedding model / dimensions
    chroma_dir = tmp_path / "chroma_mismatch"
    store_768 = ChromaVectorStore(
        persist_directory=chroma_dir,
        collection_name="shared_collection",
        expected_embedding_model="gemini-embedding-001",
        expected_embedding_dimensions=768,
    )
    store_768.upsert_chunks(
        [
            TextChunk(
                chunk_id="c1",
                text="Sample text",
                user_id="u1",
                document_id="d1",
                document_name="doc.pdf",
                page_number=1,
                chunk_index=0,
                embedding_model="gemini-embedding-001",
                embedding_dimensions=768,
            )
        ],
        [[0.01] * 768],
    )
    del store_768

    with pytest.raises(ProviderError, match="incompatible"):
        ChromaVectorStore(
            persist_directory=chroma_dir,
            collection_name="shared_collection",
            expected_embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            expected_embedding_dimensions=384,
        )


def test_chat_rejects_document_indexed_with_different_embedding_model(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'mismatch.db'}",
        jwt_secret_key="mismatch-test-secret-key-at-least-32-chars",
        llm_provider="mock",
        embedding_provider="mock",
        embedding_model="mock-v1",
        embedding_dimensions=128,
        chroma_persist_directory=str(tmp_path / "chroma_v1"),
        chroma_collection_name="col_v1",
    )
    engine = build_engine(settings.database_url)
    Base.metadata.create_all(bind=engine)
    from sqlalchemy.orm import sessionmaker

    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

    def override_db():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    store = ChromaVectorStore(
        persist_directory=settings.chroma_persist_directory,
        collection_name=settings.chroma_collection_name,
    )
    embedder_v1 = DeterministicMockEmbeddingProvider(model_name="mock-v1", dimensions=128)
    llm = MockLLMProvider()

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_embedding_provider] = lambda: embedder_v1
    app.dependency_overrides[get_llm_provider] = lambda: llm
    rate_limiter.reset()

    with TestClient(app) as client:
        token, _ = register_user(client, email="mismatch@example.com")
        headers = {"Authorization": f"Bearer {token}"}
        pdf_bytes = make_pdf_bytes(["Policy requires hardware security keys for production SSH."])
        doc_id = client.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("ssh_policy.pdf", pdf_bytes, "application/pdf")},
        ).json()["id"]
        sess_id = client.post(
            "/api/chat/sessions",
            headers=headers,
            json={"title": "Mismatch Chat", "document_id": doc_id},
        ).json()["id"]

        # Switch active embedding provider to a different model/dimension
        embedder_v2 = DeterministicMockEmbeddingProvider(model_name="mock-v2", dimensions=384)
        app.dependency_overrides[get_embedding_provider] = lambda: embedder_v2

        resp = client.post(
            f"/api/chat/sessions/{sess_id}/messages",
            headers=headers,
            json={"content": "What does the SSH policy require?"},
        )
        assert resp.status_code == 422
        assert "different embedding model/dimension" in resp.json()["detail"]
