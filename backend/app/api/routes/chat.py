from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_rag_pipeline
from app.db.session import get_db
from app.models.user import User
from app.rag.pipeline import RAGPipeline
from app.schemas.chat import (
    ChatMessageCreateRequest,
    ChatSessionCreateRequest,
    ChatSessionDetailResponse,
    ChatSessionResponse,
    ChatTurnResponse,
)
from app.security.rate_limit import limit_chat_requests
from app.services.chat_service import ChatService

router = APIRouter(prefix="/api/chat", tags=["Chat"])


def _get_chat_service(
    db: Session = Depends(get_db),
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> ChatService:
    return ChatService(db=db, rag_pipeline=rag_pipeline)


@router.post("/sessions", response_model=ChatSessionResponse, status_code=status.HTTP_201_CREATED)
def create_chat_session(
    payload: ChatSessionCreateRequest,
    current_user: User = Depends(get_current_user),
    service: ChatService = Depends(_get_chat_service),
) -> ChatSessionResponse:
    """Create a new chat session optionally scoped to one document."""
    return service.create_session(user=current_user, payload=payload)


@router.get("/sessions", response_model=list[ChatSessionResponse])
def list_chat_sessions(
    current_user: User = Depends(get_current_user),
    service: ChatService = Depends(_get_chat_service),
) -> list[ChatSessionResponse]:
    """List all chat sessions owned by the current user."""
    return service.list_sessions(user=current_user)


@router.get("/sessions/{session_id}", response_model=ChatSessionDetailResponse)
def get_chat_session(
    session_id: str,
    current_user: User = Depends(get_current_user),
    service: ChatService = Depends(_get_chat_service),
) -> ChatSessionDetailResponse:
    """Retrieve a user-owned chat session and its message history."""
    return service.get_session_detail(user=current_user, session_id=session_id)


@router.post(
    "/sessions/{session_id}/messages",
    response_model=ChatTurnResponse,
    dependencies=[Depends(limit_chat_requests)],
)
def send_chat_message(
    session_id: str,
    payload: ChatMessageCreateRequest,
    current_user: User = Depends(get_current_user),
    service: ChatService = Depends(_get_chat_service),
) -> ChatTurnResponse:
    """Ask a question within a chat session and return a grounded AI answer with sources."""
    return service.send_message(user=current_user, session_id=session_id, payload=payload)


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat_session(
    session_id: str,
    current_user: User = Depends(get_current_user),
    service: ChatService = Depends(_get_chat_service),
) -> None:
    """Delete a user-owned chat session."""
    service.delete_session(user=current_user, session_id=session_id)
