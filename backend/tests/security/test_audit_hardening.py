import json

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_llm_provider
from app.core.config import Settings, normalize_database_url
from app.core.exceptions import ProviderError
from app.providers.base import LLMProvider
from app.rag.vector_store import RetrievedChunk
from app.security.prompt_guard import validate_and_ground_llm_response
from app.security.rate_limit import rate_limiter
from tests.conftest import make_pdf_bytes, register_user


def test_normalize_database_url_converts_render_postgres_schemes() -> None:
    assert (
        normalize_database_url("postgres://u:p@host:5432/db")
        == "postgresql+psycopg://u:p@host:5432/db"
    )
    assert (
        normalize_database_url("postgresql://u:p@host:5432/db")
        == "postgresql+psycopg://u:p@host:5432/db"
    )
    assert (
        normalize_database_url("postgresql+psycopg://u:p@host:5432/db")
        == "postgresql+psycopg://u:p@host:5432/db"
    )


def test_validate_production_safety_rejects_misconfigurations() -> None:
    base_kwargs = dict(
        environment="production",
        database_url="postgresql://user:pass@db.internal:5432/secure_rag",
        jwt_secret_key="xK9#vQ2!mN7$pL4@rT8^wZ1&bC6*dF3+",
        llm_provider="gemini",
        llm_api_key="real-key-placeholder-for-test",
        embedding_provider="gemini",
        embedding_api_key="real-key-placeholder-for-test",
        frontend_origin="https://app.example.com",
    )
    Settings(**base_kwargs).validate_production_safety()

    with pytest.raises(ValueError, match="PostgreSQL"):
        Settings(**{**base_kwargs, "database_url": "sqlite:///./prod.db"}).validate_production_safety()

    with pytest.raises(ValueError, match="Mock AI"):
        Settings(**{**base_kwargs, "llm_provider": "mock"}).validate_production_safety()

    with pytest.raises(ValueError, match="LLM_API_KEY"):
        Settings(**{**base_kwargs, "llm_api_key": ""}).validate_production_safety()

    with pytest.raises(ValueError, match="FRONTEND_ORIGIN"):
        Settings(**{**base_kwargs, "frontend_origin": "*"}).validate_production_safety()


def test_citation_verification_grounds_excerpts_and_rejects_empty_citations() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="doc1_p1_c0",
            text="Quarterly net revenue grew by 18 percent year over year.",
            document_id="doc-1",
            document_name="q4.pdf",
            page_number=1,
            chunk_index=0,
            similarity=0.9,
        )
    ]

    # Empty citations with insufficient_context=False must NOT synthesize a fake citation
    no_cit_json = json.dumps(
        {
            "answer": "Revenue grew by 99 percent.",
            "insufficient_context": False,
            "citations": [],
        }
    )
    rejected = validate_and_ground_llm_response(no_cit_json, chunks)
    assert rejected.insufficient_context is True
    assert rejected.sources == []

    # Fabricated quote on a real page is replaced with actual retrieved passage snippet
    altered_quote_json = json.dumps(
        {
            "answer": "Quarterly net revenue grew by 18 percent.",
            "insufficient_context": False,
            "citations": [
                {
                    "document_id": "doc-1",
                    "document_name": "q4.pdf",
                    "page_number": 1,
                    "excerpt": "Completely invented unrelated submarine quote",
                }
            ],
        }
    )
    grounded = validate_and_ground_llm_response(altered_quote_json, chunks)
    assert grounded.insufficient_context is False
    assert len(grounded.sources) == 1
    assert "Quarterly net revenue grew by 18 percent" in grounded.sources[0].excerpt


def test_auth_rate_limiting_returns_429_with_retry_after(
    client: TestClient, test_settings: Settings
) -> None:
    test_settings.rate_limit_enabled = True
    test_settings.rate_limit_auth_per_minute = 3
    rate_limiter.reset()

    for idx in range(3):
        resp = client.post(
            "/api/auth/login",
            json={"email": f"nobody{idx}@example.com", "password": "wrong"},
        )
        assert resp.status_code == 401

    limited = client.post(
        "/api/auth/login",
        json={"email": "nobody4@example.com", "password": "wrong"},
    )
    assert limited.status_code == 429
    assert limited.headers.get("Retry-After") == "60"


def test_chat_turn_is_atomic_on_llm_failure(client: TestClient) -> None:
    class FailingLLM(LLMProvider):
        provider_name = "mock"
        model_name = "failing-mock"

        def generate_json(self, *, system_prompt: str, user_prompt: str) -> str:
            raise ProviderError("Simulated upstream LLM outage")

    token, _user = register_user(client, email="atomic@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    pdf_bytes = make_pdf_bytes(["System uptime SLA is 99.9 percent across regions."])
    doc = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("sla.pdf", pdf_bytes, "application/pdf")},
    ).json()

    sess_id = client.post(
        "/api/chat/sessions",
        headers=headers,
        json={"title": "Atomic Test", "document_id": doc["id"]},
    ).json()["id"]

    # Swap LLM provider to failing mock
    client.app.dependency_overrides[get_llm_provider] = lambda: FailingLLM()
    err_resp = client.post(
        f"/api/chat/sessions/{sess_id}/messages",
        headers=headers,
        json={"content": "What is the uptime SLA?"},
    )
    assert err_resp.status_code == 502

    # Ensure no orphaned user message was persisted in the session
    detail = client.get(f"/api/chat/sessions/{sess_id}", headers=headers).json()
    assert detail["messages"] == []
