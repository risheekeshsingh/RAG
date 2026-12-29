from dataclasses import dataclass, field
from datetime import datetime, timezone
import secrets
import threading
import time
from typing import Any

import numpy as np

from app.core.config import settings


@dataclass(slots=True)
class ChunkRecord:
    """In-memory text chunk linked to its source document and original location."""

    chunk_id: str
    document_id: str
    filename: str
    location: str
    chunk_index: int
    token_count: int
    text: str


@dataclass(slots=True)
class DocumentRecord:
    """Metadata for a document stored in a single user session."""

    document_id: str
    filename: str
    pages_or_slides: int
    chunk_count: int
    uploaded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass(slots=True)
class ChatTurn:
    """Single in-memory conversation turn kept strictly in RAM."""

    question: str
    answer: str


@dataclass
class SessionData:
    """Isolated, RAM-only state belonging to one user session."""

    token: str = field(repr=False)
    created_at: float = field(default_factory=time.monotonic)
    last_activity: float = field(default_factory=time.monotonic)
    documents: dict[str, DocumentRecord] = field(default_factory=dict)
    chunks: list[ChunkRecord] = field(default_factory=list)
    chat_history: list[ChatTurn] = field(default_factory=list, repr=False)
    embeddings: np.ndarray | None = field(default=None, repr=False)
    index: Any = field(default=None, repr=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_chat_turn(
        self,
        question: str,
        answer: str,
        *,
        max_turns: int | None = None,
    ) -> None:
        """Append a chat turn in RAM and keep only the latest max_turns entries."""
        limit = settings.rag_max_history_turns if max_turns is None else max_turns
        with self.lock:
            if limit <= 0:
                self.chat_history.clear()
                return
            self.chat_history.append(ChatTurn(question=question, answer=answer))
            if len(self.chat_history) > limit:
                self.chat_history = self.chat_history[-limit:]

    def get_recent_history(self, *, max_turns: int | None = None) -> list[ChatTurn]:
        """Return a snapshot of the most recent conversation turns."""
        limit = settings.rag_max_history_turns if max_turns is None else max_turns
        with self.lock:
            if limit <= 0:
                return []
            return list(self.chat_history[-limit:])

    def clear(self) -> None:
        """Release all document, chunk, chat history, embedding, and index references."""
        with self.lock:
            self.documents.clear()
            self.chunks.clear()
            self.chat_history.clear()
            self.embeddings = None
            self.index = None


class SessionStore:
    """Thread-safe, in-memory store for isolated user sessions."""

    def __init__(self, ttl_seconds: int | None = None) -> None:
        self._ttl_seconds = ttl_seconds
        self._sessions: dict[str, SessionData] = {}
        self._lock = threading.Lock()

    @property
    def ttl_seconds(self) -> int:
        if self._ttl_seconds is not None:
            return self._ttl_seconds
        return settings.session_ttl_seconds

    def create_session(self) -> SessionData:
        """Create a new session with a cryptographically secure random token."""
        token = secrets.token_urlsafe(32)
        now = time.monotonic()
        session = SessionData(token=token, created_at=now, last_activity=now)

        with self._lock:
            while token in self._sessions:
                token = secrets.token_urlsafe(32)
                session.token = token
            self._sessions[token] = session

        return session

    def get_session(self, token: str | None, *, touch: bool = True) -> SessionData | None:
        """Return the active session for token, expiring it if inactive past TTL."""
        if not token:
            return None

        expired_session: SessionData | None = None
        now = time.monotonic()

        with self._lock:
            session = self._sessions.get(token)
            if session is None:
                return None

            if (now - session.last_activity) >= self.ttl_seconds:
                expired_session = self._sessions.pop(token, None)
            else:
                if touch:
                    session.last_activity = now
                return session

        if expired_session is not None:
            expired_session.clear()
        return None

    def get_or_create_session(self, token: str | None) -> tuple[SessionData, bool]:
        """Return (session, is_new). Existing valid sessions have last_activity updated."""
        existing = self.get_session(token, touch=True)
        if existing is not None:
            return existing, False
        return self.create_session(), True

    def delete_session(self, token: str | None) -> bool:
        """Delete a session and immediately clear all of its in-memory data."""
        if not token:
            return False

        with self._lock:
            session = self._sessions.pop(token, None)

        if session is None:
            return False

        session.clear()
        return True

    def cleanup_expired(self) -> int:
        """Remove all sessions inactive for at least TTL seconds and free their memory."""
        now = time.monotonic()
        ttl = self.ttl_seconds
        expired: list[SessionData] = []

        with self._lock:
            expired_tokens = [
                tok
                for tok, sess in self._sessions.items()
                if (now - sess.last_activity) >= ttl
            ]
            for tok in expired_tokens:
                sess = self._sessions.pop(tok, None)
                if sess is not None:
                    expired.append(sess)

        for sess in expired:
            sess.clear()

        return len(expired)

    def active_session_count(self) -> int:
        """Return the number of currently tracked sessions (without exposing tokens)."""
        with self._lock:
            return len(self._sessions)

    def clear_all(self) -> None:
        """Clear and remove all sessions (used on shutdown and in tests)."""
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()

        for sess in sessions:
            sess.clear()


session_store = SessionStore()
