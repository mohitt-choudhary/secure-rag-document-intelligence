from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.document import Document, DocumentStatus


class DocumentRepository:
    """Repository for Document metadata with mandatory user-ownership scoping."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        *,
        user_id: str,
        original_filename: str,
        stored_filename: str,
        content_hash: str,
        mime_type: str,
        file_size: int,
        status: str = DocumentStatus.UPLOADED.value,
    ) -> Document:
        doc = Document(
            user_id=user_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            content_hash=content_hash,
            mime_type=mime_type,
            file_size=file_size,
            status=status,
        )
        self.db.add(doc)
        self.db.commit()
        self.db.refresh(doc)
        return doc

    def get_by_id_for_user(self, document_id: str, user_id: str) -> Document | None:
        stmt = select(Document).where(
            Document.id == document_id,
            Document.user_id == user_id,
        )
        return self.db.scalar(stmt)

    def get_by_hash_for_user(
        self,
        content_hash: str,
        user_id: str,
        *,
        embedding_model: str | None = None,
        embedding_dimensions: int | None = None,
    ) -> Document | None:
        stmt = select(Document).where(
            Document.user_id == user_id,
            Document.content_hash == content_hash,
            Document.status != DocumentStatus.FAILED.value,
        )
        if embedding_model is not None:
            stmt = stmt.where(Document.embedding_model == embedding_model)
        if embedding_dimensions is not None:
            stmt = stmt.where(Document.embedding_dimensions == embedding_dimensions)
        stmt = stmt.order_by(Document.created_at.desc())
        return self.db.scalar(stmt)

    def list_for_user(
        self,
        user_id: str,
        *,
        search: str | None = None,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Document]:
        stmt = select(Document).where(Document.user_id == user_id)
        if search and search.strip():
            escaped = (
                search.strip()
                .replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            stmt = stmt.where(Document.original_filename.ilike(f"%{escaped}%", escape="\\"))
        if status:
            stmt = stmt.where(Document.status == status)
        stmt = stmt.order_by(Document.created_at.desc()).limit(limit).offset(offset)
        return list(self.db.scalars(stmt).all())

    def get_stats_for_user(self, user_id: str) -> dict[str, int]:
        rows = self.db.execute(
            select(Document.status, func.count(Document.id))
            .where(Document.user_id == user_id)
            .group_by(Document.status)
        ).all()
        counts = {status_val: count for status_val, count in rows}
        total = sum(counts.values())
        return {
            "total": total,
            "completed": counts.get(DocumentStatus.COMPLETED.value, 0),
            "failed": counts.get(DocumentStatus.FAILED.value, 0),
            "processing": counts.get(DocumentStatus.PROCESSING.value, 0)
            + counts.get(DocumentStatus.UPLOADED.value, 0),
        }

    def mark_processing(self, doc: Document) -> Document:
        doc.status = DocumentStatus.PROCESSING.value
        doc.error_message = None
        self.db.commit()
        self.db.refresh(doc)
        return doc

    def mark_completed(
        self,
        doc: Document,
        *,
        page_count: int,
        chunk_count: int,
        embedding_provider: str,
        embedding_model: str,
        embedding_dimensions: int,
    ) -> Document:
        doc.status = DocumentStatus.COMPLETED.value
        doc.page_count = page_count
        doc.chunk_count = chunk_count
        doc.embedding_provider = embedding_provider
        doc.embedding_model = embedding_model
        doc.embedding_dimensions = embedding_dimensions
        doc.error_message = None
        doc.processed_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(doc)
        return doc

    def mark_failed(self, doc: Document, *, error_message: str) -> Document:
        doc.status = DocumentStatus.FAILED.value
        doc.error_message = error_message[:1000]
        doc.processed_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(doc)
        return doc

    def delete(self, doc: Document) -> None:
        self.db.delete(doc)
        self.db.commit()
