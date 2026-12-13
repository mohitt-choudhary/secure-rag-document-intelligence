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

        # Deduplicate identical files only when PostgreSQL AND ChromaDB both have active vectors
        existing = self.doc_repo.get_by_hash_for_user(
            content_hash,
            user.id,
            embedding_model=self.embedding_provider.model_name,
            embedding_dimensions=self.embedding_provider.dimensions,
        )
        reindexing = False
        if existing is not None:
            existing_vector_count = self.vector_store.count_document_chunks(
                user_id=user.id,
                document_id=existing.id,
            )
            if existing.status == DocumentStatus.COMPLETED.value and existing_vector_count > 0:
                logger.info(
                    "Skipping duplicate ingestion user=%s document=%s db_chunks=%d indexed_chunks=%d outcome=deduplicated",
                    user.id,
                    existing.id,
                    existing.chunk_count,
                    existing_vector_count,
                )
                return self._to_document_response(
                    existing,
                    user_id=user.id,
                    indexed_count=existing_vector_count,
                )

            reindexing = True
            logger.warning(
                "Reindexing document with missing vectors user=%s document=%s status=%s db_chunks=%d indexed_chunks=%d outcome=reindexing",
                user.id,
                existing.id,
                existing.status,
                existing.chunk_count,
                existing_vector_count,
            )
            doc = existing
        else:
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
        indexed_count = 0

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
            indexed_count = self.vector_store.count_document_chunks(
                user_id=user.id,
                document_id=doc.id,
            )
            if indexed_count <= 0:
                raise DocumentProcessingError("Vector store did not persist any document chunks")

            doc = self.doc_repo.mark_completed(
                doc,
                page_count=extraction.page_count,
                chunk_count=len(chunks),
                embedding_provider=self.embedding_provider.provider_name,
                embedding_model=self.embedding_provider.model_name,
                embedding_dimensions=self.embedding_provider.dimensions,
            )
            outcome = "reindexed" if reindexing else "indexed"
            logger.info(
                "Document ingestion completed user=%s document=%s pages=%d chunks=%d indexed_chunks=%d outcome=%s",
                user.id,
                doc.id,
                extraction.page_count,
                len(chunks),
                indexed_count,
                outcome,
            )
        except (DocumentProcessingError, ProviderError, RateLimitError) as exc:
            self._cleanup_partial_vectors(user_id=user.id, document_id=doc.id)
            doc = self.doc_repo.mark_failed(doc, error_message=exc.message)
            logger.warning(
                "Document ingestion failed user=%s document=%s reason=%s outcome=failed",
                user.id,
                doc.id,
                exc.error_code,
            )
            indexed_count = 0
        except Exception as exc:
            self._cleanup_partial_vectors(user_id=user.id, document_id=doc.id)
            doc = self.doc_repo.mark_failed(
                doc, error_message="Unexpected error while processing PDF document"
            )
            logger.exception(
                "Unexpected document ingestion failure user=%s document=%s error=%s outcome=failed",
                user.id,
                doc.id,
                type(exc).__name__,
            )
            indexed_count = 0

        return self._to_document_response(doc, user_id=user.id, indexed_count=indexed_count)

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
            documents=[self._to_document_response(d, user_id=user.id) for d in docs],
            stats=DocumentStatsResponse(**stats),
        )

    def get_document(self, *, user: User, document_id: str) -> DocumentResponse:
        doc = self._get_owned_document(user_id=user.id, document_id=document_id)
        return self._to_document_response(doc, user_id=user.id)

    def get_document_status(self, *, user: User, document_id: str) -> DocumentStatusResponse:
        doc = self._get_owned_document(user_id=user.id, document_id=document_id)
        indexed_count = self._get_indexed_count(doc, user_id=user.id)
        vectors_missing = doc.status == DocumentStatus.COMPLETED.value and indexed_count == 0
        error_msg = doc.error_message
        if vectors_missing:
            error_msg = (
                error_msg
                or "Vector embeddings for this document are missing from storage. Please re-upload the PDF to reindex it."
            )
            logger.warning(
                "Document status check found missing vectors user=%s document=%s db_chunks=%d indexed_chunks=0 outcome=vectors_missing",
                user.id,
                doc.id,
                doc.chunk_count,
            )
        return DocumentStatusResponse(
            id=doc.id,
            status=doc.status,
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            vectors_indexed=not vectors_missing if doc.status == DocumentStatus.COMPLETED.value else False,
            indexed_chunk_count=indexed_count,
            error_message=error_msg,
            processed_at=doc.processed_at,
        )

    def _get_indexed_count(self, doc: Document, *, user_id: str) -> int:
        if doc.status != DocumentStatus.COMPLETED.value:
            return 0
        return self.vector_store.count_document_chunks(user_id=user_id, document_id=doc.id)

    def _to_document_response(
        self,
        doc: Document,
        *,
        user_id: str,
        indexed_count: int | None = None,
    ) -> DocumentResponse:
        resolved_count = (
            indexed_count
            if indexed_count is not None
            else self._get_indexed_count(doc, user_id=user_id)
        )
        base = DocumentResponse.model_validate(doc)
        if doc.status == DocumentStatus.COMPLETED.value:
            vectors_indexed = resolved_count > 0
            error_msg = base.error_message
            if not vectors_indexed and not error_msg:
                error_msg = (
                    "Vector embeddings for this document are missing from storage. "
                    "Please re-upload the PDF to reindex it."
                )
            return base.model_copy(
                update={
                    "vectors_indexed": vectors_indexed,
                    "indexed_chunk_count": resolved_count,
                    "error_message": error_msg,
                }
            )
        return base.model_copy(
            update={
                "vectors_indexed": False,
                "indexed_chunk_count": resolved_count,
            }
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
