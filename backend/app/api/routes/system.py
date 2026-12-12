from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_llm_provider, get_vector_store
from app.core.config import Settings, get_settings
from app.db.session import check_database_health
from app.providers.base import LLMProvider
from app.rag.vector_store import ChromaVectorStore
from app.schemas.system import HealthResponse, ReadinessResponse

router = APIRouter(tags=["System"])


@router.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Liveness check confirming the FastAPI process is responsive."""
    return HealthResponse(status="ok", environment=settings.environment)


@router.get("/ready", response_model=ReadinessResponse)
def ready(
    response: Response,
    settings: Settings = Depends(get_settings),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    llm_provider: LLMProvider = Depends(get_llm_provider),
) -> ReadinessResponse:
    """Readiness check verifying PostgreSQL, ChromaDB, and local LLM availability."""
    db_status = "ok"
    vector_status = "ok"
    llm_status = "ok"

    try:
        check_database_health()
    except Exception:
        db_status = "error"

    try:
        vector_store.health_check()
    except Exception:
        vector_status = "error"

    try:
        if not llm_provider.check_health(timeout_seconds=settings.ollama_readiness_timeout_seconds):
            llm_status = "error"
    except Exception:
        llm_status = "error"

    overall = (
        "ready"
        if db_status == "ok" and vector_status == "ok" and llm_status == "ok"
        else "degraded"
    )
    if overall != "ready":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return ReadinessResponse(
        status=overall,
        database=db_status,
        vector_store=vector_status,
        llm_provider=settings.llm_provider,
        llm_status=llm_status,
        embedding_provider=settings.embedding_provider,
    )
