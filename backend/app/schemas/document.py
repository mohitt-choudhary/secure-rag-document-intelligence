from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    mime_type: str
    file_size: int
    page_count: int
    chunk_count: int
    vectors_indexed: bool = True
    indexed_chunk_count: int | None = None
    status: str
    error_message: str | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None = None


class DocumentStatusResponse(BaseModel):
    id: str
    status: str
    page_count: int
    chunk_count: int
    vectors_indexed: bool = True
    indexed_chunk_count: int | None = None
    error_message: str | None = None
    processed_at: datetime | None = None


class DocumentStatsResponse(BaseModel):
    total: int
    completed: int
    failed: int
    processing: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    stats: DocumentStatsResponse
