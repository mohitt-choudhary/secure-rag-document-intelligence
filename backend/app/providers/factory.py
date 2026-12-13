from app.core.config import Settings, get_settings
from app.core.exceptions import ProviderError
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.embedding_providers import (
    DeterministicMockEmbeddingProvider,
    GeminiEmbeddingProvider,
    LocalSentenceTransformerProvider,
    OpenAIEmbeddingProvider,
)
from app.providers.llm_providers import (
    GeminiLLMProvider,
    MockLLMProvider,
    OllamaLLMProvider,
    OpenAILLMProvider,
)


def create_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Instantiate the configured embedding provider."""
    cfg = settings or get_settings()
    if cfg.embedding_provider == "mock":
        return DeterministicMockEmbeddingProvider(
            model_name=cfg.embedding_model,
            dimensions=cfg.embedding_dimensions,
        )
    if cfg.embedding_provider == "local":
        return LocalSentenceTransformerProvider(
            model_name=cfg.embedding_model,
            dimensions=cfg.embedding_dimensions,
        )
    if cfg.embedding_provider == "gemini":
        return GeminiEmbeddingProvider(
            api_key=cfg.embedding_api_key,
            model_name=cfg.embedding_model,
            dimensions=cfg.embedding_dimensions,
            timeout_seconds=cfg.embedding_timeout_seconds,
            max_retries=cfg.embedding_max_retries,
        )
    if cfg.embedding_provider == "openai":
        return OpenAIEmbeddingProvider(
            api_key=cfg.embedding_api_key,
            model_name=cfg.embedding_model,
            dimensions=cfg.embedding_dimensions,
            timeout_seconds=cfg.embedding_timeout_seconds,
            max_retries=cfg.embedding_max_retries,
        )
    raise ProviderError(f"Unsupported embedding provider: {cfg.embedding_provider}")


def create_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Instantiate the configured LLM provider."""
    cfg = settings or get_settings()
    if cfg.llm_provider == "mock":
        return MockLLMProvider(model_name=cfg.llm_model)
    if cfg.llm_provider == "ollama":
        return OllamaLLMProvider(
            base_url=cfg.ollama_base_url,
            model_name=cfg.llm_model,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.llm_max_retries,
        )
    if cfg.llm_provider == "gemini":
        return GeminiLLMProvider(
            api_key=cfg.llm_api_key,
            model_name=cfg.llm_model,
            max_output_tokens=cfg.llm_max_output_tokens,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.llm_max_retries,
        )
    if cfg.llm_provider == "openai":
        return OpenAILLMProvider(
            api_key=cfg.llm_api_key,
            model_name=cfg.llm_model,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.llm_max_retries,
        )
    raise ProviderError(f"Unsupported LLM provider: {cfg.llm_provider}")
