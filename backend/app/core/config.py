from functools import lru_cache
from pathlib import Path
import re
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def normalize_database_url(url: str) -> str:
    """Normalize PostgreSQL URLs (e.g. Render's postgres:// or postgresql://) to psycopg v3."""
    trimmed = url.strip()
    if trimmed.startswith("postgres://"):
        return "postgresql+psycopg://" + trimmed[len("postgres://") :]
    if trimmed.startswith("postgresql://"):
        return "postgresql+psycopg://" + trimmed[len("postgresql://") :]
    return trimmed


def resolve_chroma_collection_name(
    *,
    base_name: str,
    embedding_provider: str,
    embedding_model: str,
    embedding_dimensions: int,
) -> str:
    """Return a safe, model-scoped Chroma collection name so incompatible vectors never mix.

    Preserves the legacy 'document_chunks' collection name for the original Gemini default
    or any explicitly customized collection name, while isolating other models/dimensions
    into deterministic versioned collections.
    """
    cleaned_base = base_name.strip() or "document_chunks"
    if cleaned_base != "document_chunks":
        return cleaned_base

    if (
        embedding_provider == "gemini"
        and embedding_model == "gemini-embedding-001"
        and embedding_dimensions == 768
    ):
        return cleaned_base

    model_leaf = embedding_model.split("/")[-1].lower()
    slug = re.sub(r"[^a-z0-9]+", "_", model_leaf).strip("_")[:28] or "emb"
    candidate = f"{cleaned_base}_{embedding_provider}_{slug}_{embedding_dimensions}d"
    return candidate[:63].strip("_")


class Settings(BaseSettings):
    """Centralized application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Secure RAG Document Intelligence Platform"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    # Database
    database_url: str = "sqlite:///./local_dev.db"

    # Auth & Security
    jwt_secret_key: str = Field(
        default="dev-only-insecure-secret-change-in-production-32chars",
        min_length=32,
    )
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=60, ge=5, le=1440)

    # Rate Limiting & Proxy Trust
    rate_limit_enabled: bool = True
    trust_proxy_headers: bool = False
    rate_limit_max_buckets: int = Field(default=10000, ge=100, le=200000)
    rate_limit_auth_per_minute: int = Field(default=20, ge=1, le=1000)
    rate_limit_upload_per_minute: int = Field(default=15, ge=1, le=1000)
    rate_limit_chat_per_minute: int = Field(default=30, ge=1, le=1000)

    # LLM Provider (ollama | gemini | openai | mock)
    llm_provider: Literal["gemini", "openai", "ollama", "mock"] = "gemini"
    llm_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    llm_max_output_tokens: int = Field(default=1024, ge=128, le=8192)
    llm_timeout_seconds: float = Field(default=40.0, gt=0.0, le=300.0)
    llm_max_retries: int = Field(default=1, ge=0, le=5)

    # Local Ollama Configuration
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_readiness_timeout_seconds: float = Field(default=3.0, gt=0.1, le=30.0)

    # Embedding Provider (local | gemini | openai | mock)
    embedding_provider: Literal["gemini", "openai", "local", "mock"] = "gemini"
    embedding_api_key: str = ""
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = Field(default=768, ge=64, le=4096)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)
    embedding_max_retries: int = Field(default=2, ge=0, le=5)
    warmup_local_models_on_startup: bool = False
    warmup_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)
    hf_home: str = ""

    # ChromaDB
    chroma_persist_directory: str = "./chroma_data"
    chroma_collection_name: str = "document_chunks"

    # Upload & RAG Controls
    max_upload_size: int = Field(default=10 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    upload_temp_dir: str = "./uploads"
    chunk_size: int = Field(default=500, ge=100, le=8000)
    chunk_overlap: int = Field(default=80, ge=0, le=2000)
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_similarity_threshold: float = Field(default=0.12, ge=0.0, le=1.0)
    rag_max_context_chars: int = Field(default=12000, ge=1000, le=60000)

    # CORS
    frontend_origin: str = "http://localhost:5173"

    @field_validator("database_url")
    @classmethod
    def validate_and_normalize_db_url(cls, v: str) -> str:
        return normalize_database_url(v)

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 1000)
        if v >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return v

    @model_validator(mode="after")
    def align_provider_defaults(self) -> "Settings":
        if self.llm_provider == "ollama":
            llm_explicit = "llm_model" in self.model_fields_set
            ollama_explicit = "ollama_model" in self.model_fields_set
            if llm_explicit and not ollama_explicit:
                self.ollama_model = self.llm_model
            elif not llm_explicit:
                self.llm_model = self.ollama_model
        if self.embedding_provider == "local":
            if self.embedding_model == "gemini-embedding-001":
                self.embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
            if (
                self.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
                and self.embedding_dimensions == 768
            ):
                self.embedding_dimensions = 384
        return self

    @property
    def effective_chroma_collection_name(self) -> str:
        return resolve_chroma_collection_name(
            base_name=self.chroma_collection_name,
            embedding_provider=self.embedding_provider,
            embedding_model=self.embedding_model,
            embedding_dimensions=self.embedding_dimensions,
        )

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip().rstrip("/") for origin in self.frontend_origin.split(",") if origin.strip()]

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_persist_directory)

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_temp_dir)

    def validate_production_safety(self) -> None:
        """Fail fast if unsafe defaults or misconfigurations are used in production."""
        if self.environment != "production":
            return

        insecure_markers = ("dev-only", "replace-with", "changeme", "secret")
        if any(marker in self.jwt_secret_key.lower() for marker in insecure_markers):
            raise ValueError("JWT_SECRET_KEY must be set to a strong secret in production")
        if self.database_url.startswith("sqlite"):
            raise ValueError("Production environment must use PostgreSQL, not SQLite")
        if not self.cors_origins or "*" in self.cors_origins:
            raise ValueError("FRONTEND_ORIGIN must specify explicit origin(s), not '*' in production")
        if self.llm_provider == "mock" or self.embedding_provider == "mock":
            raise ValueError("Mock AI providers are not permitted in production")
        if self.llm_provider in ("gemini", "openai") and not self.llm_api_key.strip():
            raise ValueError(f"LLM_API_KEY must be configured for provider={self.llm_provider}")
        if self.llm_provider == "ollama" and not self.ollama_base_url.strip():
            raise ValueError("OLLAMA_BASE_URL must be configured for provider=ollama")
        if self.embedding_provider in ("gemini", "openai") and not self.embedding_api_key.strip():
            raise ValueError(
                f"EMBEDDING_API_KEY must be configured for provider={self.embedding_provider}"
            )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
