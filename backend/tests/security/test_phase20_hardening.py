import json
from pathlib import Path
import time

import httpx
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.api.dependencies import get_embedding_provider, get_llm_provider, get_vector_store
from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.session import build_engine, get_db
from app.main import create_app
from app.providers.embedding_providers import (
    DeterministicMockEmbeddingProvider,
    LocalSentenceTransformerProvider,
)
from app.providers.llm_providers import MockLLMProvider, OllamaLLMProvider
from app.rag.vector_store import ChromaVectorStore
from app.security.rate_limit import SlidingWindowRateLimiter, extract_client_ip, rate_limiter
from tests.conftest import make_pdf_bytes, register_user


def _make_request(*, client_host: str, headers: dict[str, str] | None = None):
    from starlette.requests import Request

    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/auth/login",
        "headers": raw_headers,
        "client": (client_host, 12345),
        "scheme": "http",
        "server": ("127.0.0.1", 8000),
    }
    return Request(scope)


def test_extract_client_ip_proxy_trust_rules() -> None:
    # Untrusted proxy flag -> always ignore forwarding headers even from loopback
    req_loopback = _make_request(
        client_host="127.0.0.1",
        headers={"CF-Connecting-IP": "198.51.100.7", "X-Forwarded-For": "203.0.113.1, 198.51.100.8"},
    )
    assert extract_client_ip(req_loopback, trust_proxy_headers=False) == "127.0.0.1"

    # Trusted proxy flag + loopback peer -> prefer CF-Connecting-IP, fallback to rightmost XFF
    assert extract_client_ip(req_loopback, trust_proxy_headers=True) == "198.51.100.7"
    req_xff = _make_request(
        client_host="::1",
        headers={"X-Forwarded-For": "1.2.3.4, 198.51.100.9"},
    )
    assert extract_client_ip(req_xff, trust_proxy_headers=True) == "198.51.100.9"

    # Direct external peer -> NEVER trust forwarding headers even if trust_proxy_headers=True
    req_external = _make_request(
        client_host="192.0.2.55",
        headers={"CF-Connecting-IP": "198.51.100.7", "X-Forwarded-For": "203.0.113.1"},
    )
    assert extract_client_ip(req_external, trust_proxy_headers=True) == "192.0.2.55"


def test_rate_limiter_ignores_spoofed_x_forwarded_for_and_bounds_buckets(
    client: TestClient, test_settings: Settings
) -> None:
    test_settings.rate_limit_enabled = True
    test_settings.trust_proxy_headers = False
    test_settings.rate_limit_auth_per_minute = 2
    rate_limiter.reset()

    for idx in range(2):
        resp = client.post(
            "/api/auth/login",
            headers={"X-Forwarded-For": f"10.0.0.{idx + 1}"},
            json={"email": f"spoof{idx}@example.com", "password": "wrong"},
        )
        assert resp.status_code == 401

    # Third attempt with a fresh spoofed X-Forwarded-For must still be blocked
    blocked = client.post(
        "/api/auth/login",
        headers={"X-Forwarded-For": "203.0.113.99"},
        json={"email": "spoof3@example.com", "password": "wrong"},
    )
    assert blocked.status_code == 429

    # Bounded bucket eviction
    bounded = SlidingWindowRateLimiter(max_buckets=3)
    for idx in range(10):
        bounded.check(f"key-{idx}", limit=5, window_seconds=60)
    assert bounded.bucket_count() <= 3


def test_ready_endpoint_checks_ollama_connectivity_and_model_availability(
    client: TestClient,
) -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]})

    ollama_ok = OllamaLLMProvider(
        model_name="qwen2.5:3b",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
    )
    client.app.dependency_overrides[get_llm_provider] = lambda: ollama_ok
    resp_ok = client.get("/ready")
    assert resp_ok.status_code == 200
    assert resp_ok.json()["status"] == "ready"
    assert resp_ok.json()["llm_status"] == "ok"

    # Missing model -> 503 degraded
    def missing_model_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "llama3:8b"}]})

    ollama_missing = OllamaLLMProvider(
        model_name="qwen2.5:3b",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(missing_model_handler)),
    )
    client.app.dependency_overrides[get_llm_provider] = lambda: ollama_missing
    resp_missing = client.get("/ready")
    assert resp_missing.status_code == 503
    assert resp_missing.json()["status"] == "degraded"
    assert resp_missing.json()["llm_status"] == "error"

    # Stopped / unreachable Ollama -> 503 degraded
    def down_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    ollama_down = OllamaLLMProvider(
        model_name="qwen2.5:3b",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(down_handler)),
    )
    client.app.dependency_overrides[get_llm_provider] = lambda: ollama_down
    resp_down = client.get("/ready")
    assert resp_down.status_code == 503
    assert resp_down.json()["status"] == "degraded"
    assert resp_down.json()["llm_status"] == "error"


def test_ollama_model_precedence_and_pooled_client_lifecycle() -> None:
    s_default = Settings(_env_file=None, llm_provider="ollama")
    assert s_default.llm_model == "qwen2.5:3b"

    s_custom_ollama = Settings(_env_file=None, llm_provider="ollama", ollama_model="gemma3:4b")
    assert s_custom_ollama.llm_model == "gemma3:4b"

    s_explicit_llm = Settings(_env_file=None, llm_provider="ollama", llm_model="qwen2.5:latest")
    assert s_explicit_llm.llm_model == "qwen2.5:latest"
    assert s_explicit_llm.ollama_model == "qwen2.5:latest"

    provider = OllamaLLMProvider(model_name="qwen2.5:3b")
    assert provider._client.is_closed is False
    provider.close()
    assert provider._client.is_closed is True


def test_lifespan_warmup_does_not_block_on_failure(tmp_path: Path) -> None:
    class FailingLocalModel:
        def get_embedding_dimension(self) -> int:
            return 384

    class FailingEmbedder(LocalSentenceTransformerProvider):
        def warmup(self) -> None:
            raise RuntimeError("Simulated offline model load failure")

    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'warmup.db'}",
        jwt_secret_key="warmup-test-secret-key-at-least-32-chars",
        llm_provider="mock",
        embedding_provider="local",
        warmup_local_models_on_startup=True,
        warmup_timeout_seconds=2.0,
        chroma_persist_directory=str(tmp_path / "chroma_w"),
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_embedding_provider] = lambda: FailingEmbedder(
        model=FailingLocalModel()
    )
    app.dependency_overrides[get_llm_provider] = lambda: MockLLMProvider()

    with TestClient(app) as c:
        assert c.get("/health").status_code == 200


def test_deduplication_is_scoped_by_embedding_model_and_dimensions(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'dedup.db'}",
        jwt_secret_key="dedup-test-secret-key-at-least-32-chars-long",
        llm_provider="mock",
        embedding_provider="mock",
        embedding_model="mock-v1",
        embedding_dimensions=128,
        chroma_persist_directory=str(tmp_path / "chroma_d"),
        chroma_collection_name="dedup_col",
    )
    engine = build_engine(settings.database_url)
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

    def override_db():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    store_v1 = ChromaVectorStore(
        persist_directory=settings.chroma_persist_directory,
        collection_name="dedup_col_v1",
        expected_embedding_model="mock-v1",
        expected_embedding_dimensions=128,
    )
    store_v2 = ChromaVectorStore(
        persist_directory=settings.chroma_persist_directory,
        collection_name="dedup_col_v2",
        expected_embedding_model="local-384",
        expected_embedding_dimensions=384,
    )
    emb_v1 = DeterministicMockEmbeddingProvider(model_name="mock-v1", dimensions=128)
    emb_v2 = DeterministicMockEmbeddingProvider(model_name="local-384", dimensions=384)

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_vector_store] = lambda: store_v1
    app.dependency_overrides[get_embedding_provider] = lambda: emb_v1
    app.dependency_overrides[get_llm_provider] = lambda: MockLLMProvider()
    rate_limiter.reset()

    with TestClient(app) as c:
        token, _ = register_user(c, email="dedup@example.com")
        headers = {"Authorization": f"Bearer {token}"}
        pdf_bytes = make_pdf_bytes(["Quarterly security audit confirmed zero critical issues."])

        up1 = c.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("audit.pdf", pdf_bytes, "application/pdf")},
        )
        assert up1.status_code == 201
        doc1 = up1.json()
        assert doc1["embedding_model"] == "mock-v1"

        # Same model re-upload deduplicates
        up1_dup = c.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("audit.pdf", pdf_bytes, "application/pdf")},
        )
        assert up1_dup.json()["id"] == doc1["id"]

        # Switch to a different embedding model & dimension -> re-indexes into new doc & collection
        app.dependency_overrides[get_embedding_provider] = lambda: emb_v2
        app.dependency_overrides[get_vector_store] = lambda: store_v2

        up2 = c.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("audit.pdf", pdf_bytes, "application/pdf")},
        )
        assert up2.status_code == 201
        doc2 = up2.json()
        assert doc2["id"] != doc1["id"]
        assert doc2["embedding_model"] == "local-384"
        assert doc2["embedding_dimensions"] == 384


def test_security_headers_and_literal_ilike_search_escaping(
    client: TestClient, test_settings: Settings
) -> None:
    token, _ = register_user(client, email="search_esc@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    # Dev HTTP response has Cache-Control: no-store on /api/* and no HSTS
    me_dev = client.get("/api/auth/me", headers=headers)
    assert me_dev.status_code == 200
    assert me_dev.headers.get("Cache-Control") == "no-store"
    assert "Strict-Transport-Security" not in me_dev.headers

    # Production HTTPS response sets HSTS + Cache-Control
    test_settings.environment = "production"
    me_prod = client.get(
        "/api/auth/me",
        headers={**headers, "X-Forwarded-Proto": "https"},
    )
    assert me_prod.status_code == 200
    assert me_prod.headers.get("Cache-Control") == "no-store"
    assert "max-age=31536000" in me_prod.headers.get("Strict-Transport-Security", "")
    test_settings.environment = "test"

    # Literal % and _ in search must NOT act as SQL LIKE wildcards
    pdf_a = make_pdf_bytes(["Document containing alpha_1 security coverage."])
    pdf_b = make_pdf_bytes(["Document containing alphaX1 baseline security checks."])
    client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("alpha_1_report.pdf", pdf_a, "application/pdf")},
    )
    client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("alphaX1_report.pdf", pdf_b, "application/pdf")},
    )

    # Unescaped '%' would match both files; escaped '%' matches neither
    search_pct = client.get("/api/documents", headers=headers, params={"search": "alpha%"})
    assert search_pct.status_code == 200
    assert search_pct.json()["documents"] == []

    # Unescaped '_' would match both alpha_1 and alphaX1; escaped '_' matches only alpha_1
    search_under = client.get("/api/documents", headers=headers, params={"search": "alpha_1"})
    assert search_under.status_code == 200
    names = [d["original_filename"] for d in search_under.json()["documents"]]
    assert names == ["alpha_1_report.pdf"]
