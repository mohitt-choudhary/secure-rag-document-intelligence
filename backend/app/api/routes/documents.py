from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_embedding_provider, get_vector_store
from app.core.config import Settings, get_settings
from app.core.exceptions import PayloadTooLargeError
from app.db.session import get_db
from app.models.document import DocumentStatus
from app.models.user import User
from app.providers.base import EmbeddingProvider
from app.rag.vector_store import ChromaVectorStore
from app.schemas.document import DocumentListResponse, DocumentResponse, DocumentStatusResponse
from app.security.rate_limit import limit_upload_requests
from app.services.document_service import DocumentService

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _get_document_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> DocumentService:
    return DocumentService(
        db=db,
        settings=settings,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(limit_upload_requests)],
)
async def upload_document(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    service: DocumentService = Depends(_get_document_service),
) -> DocumentResponse:
    """Upload a PDF document, validate it, extract page text, chunk, and index vectors."""
    max_bytes = settings.max_upload_size
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            max_mb = max_bytes / (1024 * 1024)
            raise PayloadTooLargeError(f"File exceeds maximum allowed size of {max_mb:.1f} MB")
        chunks.append(chunk)

    file_bytes = b"".join(chunks)
    # Offload CPU-bound PDF parsing & blocking provider/vector calls off the asyncio event loop
    return await run_in_threadpool(
        service.upload_and_ingest,
        user=current_user,
        filename=file.filename,
        content_type=file.content_type,
        file_bytes=file_bytes,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    search: str | None = Query(default=None, max_length=120),
    status_filter: DocumentStatus | None = Query(default=None, alias="status"),
    current_user: User = Depends(get_current_user),
    service: DocumentService = Depends(_get_document_service),
) -> DocumentListResponse:
    """List documents owned by the authenticated user with summary statistics."""
    return service.list_documents(
        user=current_user,
        search=search,
        status=status_filter.value if status_filter else None,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    service: DocumentService = Depends(_get_document_service),
) -> DocumentResponse:
    """Fetch metadata for a specific document owned by the current user."""
    return service.get_document(user=current_user, document_id=document_id)


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
def get_document_status(
    document_id: str,
    current_user: User = Depends(get_current_user),
    service: DocumentService = Depends(_get_document_service),
) -> DocumentStatusResponse:
    """Fetch ingestion processing status for a user-owned document."""
    return service.get_document_status(user=current_user, document_id=document_id)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    service: DocumentService = Depends(_get_document_service),
) -> None:
    """Delete a user-owned document and all of its vector embeddings."""
    service.delete_document(user=current_user, document_id=document_id)
