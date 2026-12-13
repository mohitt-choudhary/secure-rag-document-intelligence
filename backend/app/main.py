import asyncio
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.dependencies import get_embedding_provider, get_llm_provider
from app.api.routes import auth, chat, documents, system
from app.core.config import get_settings
from app.core.exceptions import AppError, RateLimitError
from app.core.logging import configure_logging, get_logger
from app.db.base import Base
from app.db.session import get_engine
import app.models  # noqa: F401

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings_provider = app.dependency_overrides.get(get_settings, get_settings)
    settings = settings_provider()
    configure_logging(settings.log_level)
    settings.validate_production_safety()
    # Ensure tables exist for local SQLite quickstart; production uses Alembic migrations
    if settings.database_url.startswith("sqlite"):
        Base.metadata.create_all(bind=get_engine())

    if settings.hf_home.strip():
        os.environ.setdefault("HF_HOME", settings.hf_home.strip())

    if settings.warmup_local_models_on_startup and settings.embedding_provider == "local":
        try:
            embedder_provider = app.dependency_overrides.get(
                get_embedding_provider, get_embedding_provider
            )
            embedder = embedder_provider()
            warmup_fn = getattr(embedder, "warmup", None)
            if callable(warmup_fn):
                await asyncio.wait_for(
                    run_in_threadpool(warmup_fn),
                    timeout=settings.warmup_timeout_seconds,
                )
                logger.info("Local embedding model warmed up successfully")
        except TimeoutError:
            logger.warning(
                "Local embedding model warmup timed out after %.1fs; will load lazily on demand",
                settings.warmup_timeout_seconds,
            )
        except Exception as exc:
            logger.warning("Local embedding model warmup failed: %s", type(exc).__name__)

    logger.info("Application started in environment=%s", settings.environment)
    yield

    try:
        llm_factory = app.dependency_overrides.get(get_llm_provider, get_llm_provider)
        if llm_factory is get_llm_provider and get_llm_provider.cache_info().currsize == 0:
            pass
        else:
            llm = llm_factory()
            close_fn = getattr(llm, "close", None)
            if callable(close_fn):
                close_fn()
    except Exception:
        logger.debug("Ignoring error while closing LLM provider during shutdown")
    logger.info("Application shutting down")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        docs_url="/docs" if settings.environment != "production" else None,
        redoc_url="/redoc" if settings.environment != "production" else None,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["Pragma"] = "no-cache"

        active_settings = app.dependency_overrides.get(get_settings, get_settings)()
        is_https = (
            request.url.scheme == "https"
            or request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower() == "https"
        )
        if active_settings.environment == "production" and is_https:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response

    @app.exception_handler(AppError)
    async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
        headers = {"Retry-After": "60"} if isinstance(exc, RateLimitError) else None
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_code": exc.error_code},
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"loc": err.get("loc", []), "msg": err.get("msg", "Invalid input"), "type": err.get("type", "")}
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"detail": "Validation failed", "error_code": "validation_error", "errors": errors},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred", "error_code": "internal_error"},
        )

    app.include_router(system.router)
    app.include_router(auth.router)
    app.include_router(documents.router)
    app.include_router(chat.router)

    return app


app = create_app()
