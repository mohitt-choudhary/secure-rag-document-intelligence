import os

import pytest

from app.core.config import Settings
from app.providers.factory import create_embedding_provider, create_llm_provider

RUN_LIVE = os.getenv("RUN_LIVE_PROVIDER_TESTS") == "1"


@pytest.mark.skipif(
    not RUN_LIVE,
    reason="Set RUN_LIVE_PROVIDER_TESTS=1 with real API keys to verify live provider connectivity",
)
def test_live_gemini_provider_connectivity() -> None:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY", "")
    if not api_key:
        pytest.skip("GEMINI_API_KEY / LLM_API_KEY not set")

    settings = Settings(
        llm_provider="gemini",
        llm_api_key=api_key,
        llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        embedding_provider="gemini",
        embedding_api_key=api_key,
        embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
        embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "768")),
    )
    embedder = create_embedding_provider(settings)
    vectors = embedder.embed_texts(["Secure RAG health connectivity test."], task_type="document")
    assert len(vectors) == 1
    assert len(vectors[0]) == settings.embedding_dimensions

    llm = create_llm_provider(settings)
    raw = llm.generate_json(
        system_prompt='Return JSON: {"status": "ok"}',
        user_prompt="Respond with status ok.",
    )
    assert "ok" in raw.lower()
