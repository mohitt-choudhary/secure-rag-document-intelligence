from abc import ABC, abstractmethod
from collections.abc import Callable
import random
import time
from typing import TypeVar

from app.core.exceptions import ProviderError, RateLimitError
from app.core.logging import get_logger

logger = get_logger(__name__)
T = TypeVar("T")


class EmbeddingProvider(ABC):
    """Abstract base class for text embedding providers."""

    provider_name: str
    model_name: str
    dimensions: int

    @abstractmethod
    def embed_texts(self, texts: list[str], *, task_type: str = "document") -> list[list[float]]:
        """Generate vector embeddings for a batch of texts."""

    def embed_query(self, query: str) -> list[float]:
        """Generate a vector embedding for a single user query."""
        vectors = self.embed_texts([query], task_type="query")
        if len(vectors) != 1:
            raise ProviderError("Embedding provider returned unexpected vector count for query")
        return vectors[0]


class LLMProvider(ABC):
    """Abstract base class for grounded JSON response generation."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate_json(self, *, system_prompt: str, user_prompt: str) -> str:
        """Generate a raw JSON string response given system instructions and user prompt."""

    def check_health(self, *, timeout_seconds: float = 3.0) -> bool:
        """Verify provider reachability/model readiness when applicable."""
        return True

    def close(self) -> None:
        """Release underlying HTTP/network resources on shutdown."""
        return None


def validate_embedding_vectors(vectors: list[list[float]], expected_dim: int) -> list[list[float]]:
    """Ensure embedding output is non-empty and matches configured vector dimensionality."""
    if not vectors:
        raise ProviderError("Embedding provider returned no vectors")
    for vec in vectors:
        if len(vec) != expected_dim:
            raise ProviderError(
                f"Embedding dimension mismatch: expected {expected_dim}, got {len(vec)}"
            )
    return vectors


_TRANSIENT_HTTP_STATUS_CODES = frozenset({408, 500, 502, 503, 504})


def extract_http_status_code(exc: Exception) -> int | None:
    """Extract numeric HTTP status code from upstream SDK or HTTP exceptions when available."""
    for raw in (
        getattr(exc, "code", None),
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ):
        if isinstance(raw, int) and not isinstance(raw, bool) and 100 <= raw <= 599:
            return raw
    return None


def is_rate_limit_error(exc: Exception) -> bool:
    if extract_http_status_code(exc) == 429:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in ("429", "rate limit", "ratelimit", "resource_exhausted", "quota"))


def is_transient_error(exc: Exception) -> bool:
    if is_rate_limit_error(exc):
        return True
    status_code = extract_http_status_code(exc)
    if status_code in _TRANSIENT_HTTP_STATUS_CODES:
        return True
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "timeout",
            "timed out",
            "deadline_exceeded",
            "504",
            "503",
            "502",
            "500",
            "408",
            "temporarily",
            "connection",
        )
    )


def call_with_retry(fn: Callable[[], T], *, max_retries: int, operation: str) -> T:
    """Execute a provider call with bounded exponential backoff on transient failures."""
    attempt = 0
    while True:
        try:
            return fn()
        except (ProviderError, RateLimitError):
            raise
        except Exception as exc:
            status_code = extract_http_status_code(exc)
            status_suffix = f" (status={status_code})" if status_code is not None else ""
            if attempt >= max_retries or not is_transient_error(exc):
                logger.warning(
                    "Provider operation '%s' failed: %s%s",
                    operation,
                    type(exc).__name__,
                    status_suffix,
                )
                if is_rate_limit_error(exc):
                    raise RateLimitError(f"{operation} rate limit exceeded; please retry shortly") from exc
                raise ProviderError(f"{operation} failed due to an upstream provider error") from exc

            delay = min(8.0, (0.5 * (2**attempt)) + random.uniform(0.05, 0.25))
            logger.info(
                "Retrying '%s' after transient failure%s (attempt %d/%d)",
                operation,
                status_suffix,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)
            attempt += 1
