import uuid

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import (
    DocumentProcessingError,
    NotFoundError,
    ProviderError,
    RateLimitError,
)
from app.core.logging import get_logger
from app.models.document import Document, DocumentStatus
from app.models.user import User
from app.providers.base import EmbeddingProvider
from app.rag.chunker import SentenceAwareChunker
from app.rag.pdf_extractor import extract_pdf_pages
from app.rag.vector_store import ChromaVectorStore
from app.repositories.document_repository import DocumentRepository
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    DocumentStatsResponse,
    DocumentStatusResponse,
)
from app.security.file_validation import validate_pdf_upload

logger = get_logger(__name__)


class DocumentService:
    """Coordinates secure PDF validation, text extraction, chunking, embedding, and cleanup."""

    def __init__(
        self,
        *,
        db: Session,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        vector_store: ChromaVectorStore,
    ) -> None:
        self.db = db
        self.settings = settings
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.doc_repo = DocumentRepository(db)

    def upload_and_ingest(
        self,
        *,
        user: User,
        filename: str | None,
        content_type: str | None,
        file_bytes: bytes,
    ) -> DocumentResponse:
        sanitized_name, content_hash = validate_pdf_upload(
            filename=filename,
            content_type=content_type,
            data=file_bytes,
            max_size=self.settings.max_upload_size,
        )

        # Deduplicate identical files only when already indexed by the active embedding model/dimension
        existing = self.doc_repo.get_by_hash_for_user(
            content_hash,
            user.id,
            embedding_model=self.embedding_provider.model_name,
            embedding_dimensions=self.embedding_provider.dimensions,
        )
        if existing is not None:
            logger.info("Skipping duplicate ingestion for user=%s document=%s", user.id, existing.id)
            return DocumentResponse.model_validate(existing)

        stored_filename = f"{uuid.uuid4()}.pdf"
        doc = self.doc_repo.create(
            user_id=user.id,
            original_filename=sanitized_name,
            stored_filename=stored_filename,
            content_hash=content_hash,
            mime_type="application/pdf",
            file_size=len(file_bytes),
            status=DocumentStatus.UPLOADED.value,
        )

        doc = self.doc_repo.mark_processing(doc)

        try:
            extraction = extract_pdf_pages(file_bytes)
            chunker = SentenceAwareChunker(
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            chunks = chunker.chunk_pages(
                extraction.pages,
                user_id=user.id,
                document_id=doc.id,
                document_name=doc.original_filename,
                embedding_model=self.embedding_provider.model_name,
                embedding_dimensions=self.embedding_provider.dimensions,
            )
            if not chunks:
                raise DocumentProcessingError("No text chunks could be generated from PDF")

            embeddings = self._embed_in_batches([c.text for c in chunks])
            self.vector_store.upsert_chunks(chunks, embeddings)

            doc = self.doc_repo.mark_completed(
                doc,
                page_count=extraction.page_count,
                chunk_count=len(chunks),
                embedding_provider=self.embedding_provider.provider_name,
                embedding_model=self.embedding_provider.model_name,
                embedding_dimensions=self.embedding_provider.dimensions,
            )
            logger.info(
                "Document ingested user=%s document=%s pages=%d chunks=%d",
                user.id,
                doc.id,
                extraction.page_count,
                len(chunks),
            )
        except (DocumentProcessingError, ProviderError, RateLimitError) as exc:
            self._cleanup_partial_vectors(user_id=user.id, document_id=doc.id)
            doc = self.doc_repo.mark_failed(doc, error_message=exc.message)
            logger.warning("Document ingestion failed document=%s reason=%s", doc.id, exc.error_code)
        except Exception as exc:
            self._cleanup_partial_vectors(user_id=user.id, document_id=doc.id)
            doc = self.doc_repo.mark_failed(
                doc, error_message="Unexpected error while processing PDF document"
            )
            logger.exception("Unexpected document ingestion failure document=%s: %s", doc.id, type(exc).__name__)

        return DocumentResponse.model_validate(doc)

    def list_documents(
        self,
        *,
        user: User,
        search: str | None = None,
        status: str | None = None,
    ) -> DocumentListResponse:
        docs = self.doc_repo.list_for_user(user.id, search=search, status=status)
        stats = self.doc_repo.get_stats_for_user(user.id)
        return DocumentListResponse(
            documents=[DocumentResponse.model_validate(d) for d in docs],
            stats=DocumentStatsResponse(**stats),
        )

    def get_document(self, *, user: User, document_id: str) -> DocumentResponse:
        doc = self._get_owned_document(user_id=user.id, document_id=document_id)
        return DocumentResponse.model_validate(doc)

    def get_document_status(self, *, user: User, document_id: str) -> DocumentStatusResponse:
        doc = self._get_owned_document(user_id=user.id, document_id=document_id)
        return DocumentStatusResponse(
            id=doc.id,
            status=doc.status,
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            error_message=doc.error_message,
            processed_at=doc.processed_at,
        )

    def delete_document(self, *, user: User, document_id: str) -> None:
        doc = self._get_owned_document(user_id=user.id, document_id=document_id)
        self.vector_store.delete_document_chunks(user_id=user.id, document_id=doc.id)
        self.doc_repo.delete(doc)
        logger.info("Document deleted user=%s document=%s", user.id, document_id)

    def _get_owned_document(self, *, user_id: str, document_id: str) -> Document:
        doc = self.doc_repo.get_by_id_for_user(document_id, user_id)
        if doc is None:
            raise NotFoundError("Document not found")
        return doc

    def _embed_in_batches(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            all_vectors.extend(self.embedding_provider.embed_texts(batch, task_type="document"))
        return all_vectors

    def _cleanup_partial_vectors(self, *, user_id: str, document_id: str) -> None:
        try:
            self.vector_store.delete_document_chunks(user_id=user_id, document_id=document_id)
        except Exception:
            logger.warning("Failed to clean up partial vectors for document=%s", document_id)
