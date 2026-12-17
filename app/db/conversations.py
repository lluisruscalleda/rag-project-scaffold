"""Short-lived stay snapshots; no chat transcripts, prices or availability."""

from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, update
from sqlalchemy.dialects.postgresql import insert

from app.config import get_settings
from app.db.models import ConversationSession
from app.db.postgres import get_session_factory

_TTL = timedelta(hours=24)
_memory: dict[str, ConversationSession] = {}
_lock = Lock()


class StaleConversation(Exception):
    pass


def load(key: str) -> ConversationSession | None:
    if get_settings().use_in_memory_vectorstore:
        with _lock:
            row = _memory.get(key)
    else:
        with get_session_factory()() as db:
            row = db.get(ConversationSession, key)
    return row if row and row.expires_at > datetime.now(timezone.utc) else None


def save(key: str, state: dict[str, Any], previous: ConversationSession | None) -> None:
    """Compare revisions so concurrent responses cannot silently overwrite a turn."""
    now = datetime.now(timezone.utc)
    values = dict(state=state, revision=uuid4().hex, expires_at=now + _TTL)
    if get_settings().use_in_memory_vectorstore:
        with _lock:
            for expired in [k for k, row in _memory.items() if row.expires_at <= now]:
                del _memory[expired]
            if _memory.get(key) is not previous:
                raise StaleConversation
            _memory[key] = ConversationSession(key=key, **values)
        return

    with get_session_factory().begin() as db:
        db.execute(delete(ConversationSession).where(ConversationSession.expires_at <= now))
        if previous is None:
            stmt = insert(ConversationSession).values(key=key, **values).on_conflict_do_nothing()
        else:
            stmt = update(ConversationSession).where(
                ConversationSession.key == key, ConversationSession.revision == previous.revision
            ).values(**values)
        if db.execute(stmt.returning(ConversationSession.key)).scalar_one_or_none() is None:
            raise StaleConversation
