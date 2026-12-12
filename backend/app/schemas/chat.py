from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SourceReference(BaseModel):
    document_id: str
    document_name: str
    page_number: int
    excerpt: str
    score: float | None = None


class ChatSessionCreateRequest(BaseModel):
    title: str = Field(default="New Document Chat", min_length=1, max_length=200)
    document_id: str | None = None


class ChatMessageCreateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    document_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class ChatMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    role: str
    content: str
    sources: list[SourceReference] = Field(default_factory=list)
    insufficient_context: bool = False
    created_at: datetime


class ChatSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    document_id: str | None = None
    created_at: datetime
    updated_at: datetime


class ChatSessionDetailResponse(ChatSessionResponse):
    messages: list[ChatMessageResponse] = Field(default_factory=list)


class ChatTurnResponse(BaseModel):
    session_id: str
    user_message: ChatMessageResponse
    assistant_message: ChatMessageResponse
