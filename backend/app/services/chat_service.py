from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError, ValidationError
from app.core.logging import get_logger
from app.models.chat import ChatMessage
from app.models.document import DocumentStatus
from app.models.user import User
from app.rag.pipeline import RAGPipeline
from app.repositories.chat_repository import ChatRepository
from app.repositories.document_repository import DocumentRepository
from app.schemas.chat import (
    ChatMessageCreateRequest,
    ChatMessageResponse,
    ChatSessionCreateRequest,
    ChatSessionDetailResponse,
    ChatSessionResponse,
    ChatTurnResponse,
    SourceReference,
)

logger = get_logger(__name__)


class ChatService:
    """Manages user chat sessions and executes grounded RAG question answering."""

    def __init__(self, *, db: Session, rag_pipeline: RAGPipeline) -> None:
        self.db = db
        self.rag_pipeline = rag_pipeline
        self.chat_repo = ChatRepository(db)
        self.doc_repo = DocumentRepository(db)

    def create_session(self, *, user: User, payload: ChatSessionCreateRequest) -> ChatSessionResponse:
        if payload.document_id:
            doc = self.doc_repo.get_by_id_for_user(payload.document_id, user.id)
            if doc is None:
                raise NotFoundError("Selected document not found")

        session = self.chat_repo.create_session(
            user_id=user.id,
            title=payload.title,
            document_id=payload.document_id,
        )
        return ChatSessionResponse.model_validate(session)

    def list_sessions(self, *, user: User) -> list[ChatSessionResponse]:
        sessions = self.chat_repo.list_sessions_for_user(user.id)
        return [ChatSessionResponse.model_validate(s) for s in sessions]

    def get_session_detail(self, *, user: User, session_id: str) -> ChatSessionDetailResponse:
        session = self.chat_repo.get_session_for_user(session_id, user.id, include_messages=True)
        if session is None:
            raise NotFoundError("Chat session not found")

        return ChatSessionDetailResponse(
            id=session.id,
            title=session.title,
            document_id=session.document_id,
            created_at=session.created_at,
            updated_at=session.updated_at,
            messages=[self._to_message_response(m) for m in session.messages],
        )

    def delete_session(self, *, user: User, session_id: str) -> None:
        session = self.chat_repo.get_session_for_user(session_id, user.id)
        if session is None:
            raise NotFoundError("Chat session not found")
        self.chat_repo.delete_session(session)

    def send_message(
        self,
        *,
        user: User,
        session_id: str,
        payload: ChatMessageCreateRequest,
    ) -> ChatTurnResponse:
        session = self.chat_repo.get_session_for_user(session_id, user.id)
        if session is None:
            raise NotFoundError("Chat session not found")

        question = payload.content.strip()
        if not question:
            raise ValidationError("Message content cannot be empty")

        target_document_id = payload.document_id or session.document_id
        if target_document_id:
            doc = self.doc_repo.get_by_id_for_user(target_document_id, user.id)
            if doc is None:
                raise NotFoundError("Referenced document not found")
            if doc.status != DocumentStatus.COMPLETED.value:
                raise ValidationError("Selected document has not completed processing")
            active_model = self.rag_pipeline.embedding_provider.model_name
            active_dims = self.rag_pipeline.embedding_provider.dimensions
            if (doc.embedding_model and doc.embedding_model != active_model) or (
                doc.embedding_dimensions and doc.embedding_dimensions != active_dims
            ):
                raise ValidationError(
                    "Document was indexed with a different embedding model/dimension; please re-upload it."
                )
            indexed_chunks = self.rag_pipeline.vector_store.count_document_chunks(
                user_id=user.id,
                document_id=doc.id,
            )
            if indexed_chunks == 0:
                logger.warning(
                    "Chat blocked due to missing vector index user=%s document=%s db_chunks=%d indexed_chunks=0",
                    user.id,
                    doc.id,
                    doc.chunk_count,
                )
                raise ValidationError(
                    "Vector embeddings for this document are missing from storage. "
                    "Please re-upload the PDF to reindex it."
                )
        else:
            completed_docs = self.doc_repo.list_for_user(
                user.id,
                status=DocumentStatus.COMPLETED.value,
            )
            if completed_docs:
                total_indexed = sum(
                    self.rag_pipeline.vector_store.count_document_chunks(
                        user_id=user.id,
                        document_id=d.id,
                    )
                    for d in completed_docs
                )
                if total_indexed == 0:
                    logger.warning(
                        "Chat blocked due to missing vector index across completed docs user=%s docs=%d indexed_chunks=0",
                        user.id,
                        len(completed_docs),
                    )
                    raise ValidationError(
                        "Vector embeddings for your completed documents are missing from storage. "
                        "Please re-upload your PDF(s) to reindex them."
                    )

        rag_result = self.rag_pipeline.answer_question(
            user_id=user.id,
            question=question,
            document_id=target_document_id,
            top_k=payload.top_k,
        )

        new_title = None
        if session.title == "New Document Chat":
            new_title = question[:57] + "..." if len(question) > 60 else question

        user_msg, assistant_msg = self.chat_repo.add_turn_messages(
            session=session,
            user_content=question,
            assistant_content=rag_result.answer,
            sources_json=[src.model_dump() for src in rag_result.sources],
            insufficient_context=rag_result.insufficient_context,
            new_title=new_title,
        )

        return ChatTurnResponse(
            session_id=session.id,
            user_message=self._to_message_response(user_msg),
            assistant_message=self._to_message_response(assistant_msg),
        )

    @staticmethod
    def _to_message_response(message: ChatMessage) -> ChatMessageResponse:
        sources = [SourceReference(**item) for item in (message.sources_json or [])]
        return ChatMessageResponse(
            id=message.id,
            session_id=message.session_id,
            role=message.role,
            content=message.content,
            sources=sources,
            insufficient_context=message.insufficient_context,
            created_at=message.created_at,
        )
