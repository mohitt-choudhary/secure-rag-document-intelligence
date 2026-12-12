import hashlib
import math
import re
import threading
from typing import Any

from app.core.exceptions import ProviderError
from app.providers.base import (
    EmbeddingProvider,
    call_with_retry,
    validate_embedding_vectors,
)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


class DeterministicMockEmbeddingProvider(EmbeddingProvider):
    """Offline deterministic embedding provider using hashed token projections.

    Produces unit-normalized vectors so lexical overlap translates into cosine similarity
    for deterministic unit and integration tests without network calls.
    """

    def __init__(self, model_name: str = "mock-embedding-v1", dimensions: int = 128) -> None:
        self.provider_name = "mock"
        self.model_name = model_name
        self.dimensions = dimensions

    def embed_texts(self, texts: list[str], *, task_type: str = "document") -> list[list[float]]:
        if not texts:
            return []
        vectors = [self._encode(text) for text in texts]
        return validate_embedding_vectors(vectors, self.dimensions)

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            tokens = [text.lower() or "empty"]

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


class LocalSentenceTransformerProvider(EmbeddingProvider):
    """Local offline embedding provider backed by Sentence Transformers on CPU."""

    def __init__(
        self,
        *,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dimensions: int = 384,
        model: Any | None = None,
    ) -> None:
        self.provider_name = "local"
        self.model_name = model_name
        self.dimensions = dimensions
        self._model = model
        self._lock = threading.Lock()

    def warmup(self) -> None:
        """Eagerly load the embedding model into memory during startup."""
        _ = self._get_model()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    loaded = SentenceTransformer(self.model_name, device="cpu")
                except Exception as exc:
                    raise ProviderError(
                        f"Failed to load local embedding model '{self.model_name}'"
                    ) from exc

                dim_fn = getattr(loaded, "get_embedding_dimension", None) or getattr(
                    loaded, "get_sentence_embedding_dimension", None
                )
                actual_dim = dim_fn() if callable(dim_fn) else None
                if actual_dim is not None and int(actual_dim) != self.dimensions:
                    raise ProviderError(
                        f"Local embedding dimension mismatch for '{self.model_name}': "
                        f"expected {self.dimensions}, got {actual_dim}"
                    )
                self._model = loaded
        return self._model

    def embed_texts(self, texts: list[str], *, task_type: str = "document") -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        try:
            # Use identical L2 normalization for both document indexing and query retrieval
            encoded = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors = [
                [float(val) for val in (row.tolist() if hasattr(row, "tolist") else row)]
                for row in encoded
            ]
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError("Local embedding generation failed") from exc

        return validate_embedding_vectors(vectors, self.dimensions)


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini embedding provider using the official google-genai SDK."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        dimensions: int = 768,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ProviderError("EMBEDDING_API_KEY is required when EMBEDDING_PROVIDER=gemini")
        from google import genai

        self.provider_name = "gemini"
        self.model_name = model_name
        self.dimensions = dimensions
        self.max_retries = max_retries
        self.client = genai.Client(api_key=api_key, http_options={"timeout": int(timeout_seconds * 1000)})

    def embed_texts(self, texts: list[str], *, task_type: str = "document") -> list[list[float]]:
        if not texts:
            return []
        from google.genai import types

        gemini_task = "RETRIEVAL_QUERY" if task_type == "query" else "RETRIEVAL_DOCUMENT"

        def _call() -> list[list[float]]:
            response = self.client.models.embed_content(
                model=self.model_name,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=gemini_task,
                    output_dimensionality=self.dimensions,
                ),
            )
            embeddings = [list(item.values) for item in (response.embeddings or [])]
            return validate_embedding_vectors(embeddings, self.dimensions)

        return call_with_retry(_call, max_retries=self.max_retries, operation="gemini_embed_content")


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI embedding provider using the official openai SDK."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        dimensions: int = 1536,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ProviderError("EMBEDDING_API_KEY is required when EMBEDDING_PROVIDER=openai")
        from openai import OpenAI

        self.provider_name = "openai"
        self.model_name = model_name
        self.dimensions = dimensions
        self.max_retries = max_retries
        self.client = OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0)

    def embed_texts(self, texts: list[str], *, task_type: str = "document") -> list[list[float]]:
        if not texts:
            return []

        def _call() -> list[list[float]]:
            kwargs: dict = {"model": self.model_name, "input": texts}
            if self.model_name.startswith("text-embedding-3"):
                kwargs["dimensions"] = self.dimensions
            response = self.client.embeddings.create(**kwargs)
            embeddings = [list(item.embedding) for item in response.data]
            return validate_embedding_vectors(embeddings, self.dimensions)

        return call_with_retry(_call, max_retries=self.max_retries, operation="openai_embeddings")
