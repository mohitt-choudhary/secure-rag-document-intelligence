from functools import lru_cache

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError
from app.db.session import get_db
from app.models.user import User
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.factory import create_embedding_provider, create_llm_provider
from app.rag.pipeline import RAGPipeline
from app.rag.vector_store import ChromaVectorStore
from app.repositories.user_repository import UserRepository
from app.security.jwt import decode_access_token

bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Authenticate the current user from the Authorization Bearer JWT."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Authentication credentials were not provided")

    payload = decode_access_token(credentials.credentials)
    user_id = str(payload["sub"])
    user = UserRepository(db).get_by_id(user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("User account not found or inactive")
    return user


@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
    return create_embedding_provider(get_settings())


@lru_cache
def get_vector_store() -> ChromaVectorStore:
    settings = get_settings()
    return ChromaVectorStore(
        persist_directory=settings.chroma_persist_directory,
        collection_name=settings.effective_chroma_collection_name,
        expected_embedding_model=settings.embedding_model,
        expected_embedding_dimensions=settings.embedding_dimensions,
    )


@lru_cache
def get_llm_provider() -> LLMProvider:
    return create_llm_provider(get_settings())


def get_rag_pipeline(
    settings: Settings = Depends(get_settings),
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
    llm_provider: LLMProvider = Depends(get_llm_provider),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> RAGPipeline:
    return RAGPipeline(
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
        vector_store=vector_store,
        settings=settings,
    )
