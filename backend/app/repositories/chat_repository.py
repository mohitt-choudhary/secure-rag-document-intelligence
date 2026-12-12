from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models.chat import ChatMessage, ChatSession


class ChatRepository:
    """Repository for ChatSession and ChatMessage with user-ownership enforcement."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create_session(
        self,
        *,
        user_id: str,
        title: str,
        document_id: str | None = None,
    ) -> ChatSession:
        session = ChatSession(
            user_id=user_id,
            title=title.strip()[:200] or "New Document Chat",
            document_id=document_id,
        )
        self.db.add(session)
        self.db.commit()
        self.db.refresh(session)
        return session

    def get_session_for_user(
        self,
        session_id: str,
        user_id: str,
        *,
        include_messages: bool = False,
    ) -> ChatSession | None:
        stmt = select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == user_id,
        )
        if include_messages:
            stmt = stmt.options(selectinload(ChatSession.messages))
        return self.db.scalar(stmt)

    def list_sessions_for_user(self, user_id: str, *, limit: int = 50) -> list[ChatSession]:
        stmt = (
            select(ChatSession)
            .where(ChatSession.user_id == user_id)
            .order_by(ChatSession.updated_at.desc())
            .limit(limit)
        )
        return list(self.db.scalars(stmt).all())

    def add_message(
        self,
        *,
        session: ChatSession,
        role: str,
        content: str,
        sources_json: list[dict] | None = None,
        insufficient_context: bool = False,
    ) -> ChatMessage:
        message = ChatMessage(
            session_id=session.id,
            role=role,
            content=content,
            sources_json=sources_json,
            insufficient_context=insufficient_context,
        )
        self.db.add(message)
        session.updated_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(message)
        return message

    def add_turn_messages(
        self,
        *,
        session: ChatSession,
        user_content: str,
        assistant_content: str,
        sources_json: list[dict] | None = None,
        insufficient_context: bool = False,
        new_title: str | None = None,
    ) -> tuple[ChatMessage, ChatMessage]:
        """Persist user and assistant messages atomically in a single transaction."""
        now = datetime.now(timezone.utc)
        user_msg = ChatMessage(
            session_id=session.id,
            role="user",
            content=user_content,
            created_at=now,
        )
        assistant_msg = ChatMessage(
            session_id=session.id,
            role="assistant",
            content=assistant_content,
            sources_json=sources_json,
            insufficient_context=insufficient_context,
            created_at=now,
        )
        self.db.add(user_msg)
        self.db.add(assistant_msg)
        if new_title:
            session.title = new_title.strip()[:200] or session.title
        session.updated_at = now
        self.db.commit()
        self.db.refresh(user_msg)
        self.db.refresh(assistant_msg)
        return user_msg, assistant_msg

    def update_session_title(self, session: ChatSession, title: str) -> ChatSession:
        session.title = title.strip()[:200] or session.title
        self.db.commit()
        self.db.refresh(session)
        return session

    def delete_session(self, session: ChatSession) -> None:
        self.db.delete(session)
        self.db.commit()
