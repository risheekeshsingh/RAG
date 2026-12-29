from fastapi import APIRouter, Request, Response

from app.api.session_utils import (
    clear_session_cookie,
    get_session_token,
    set_session_cookie,
)
from app.core.config import settings
from app.services.session_store import session_store

router = APIRouter(prefix="/sessions", tags=["Sessions"])


@router.post("")
async def create_or_refresh_session(request: Request, response: Response):
    """Create a new isolated session (or refresh the active one) via HttpOnly cookie."""
    session, _ = session_store.get_or_create_session(get_session_token(request))
    set_session_cookie(response, request, session.token)

    with session.lock:
        document_count = len(session.documents)
        chunk_count = len(session.chunks)

    return {
        "status": "active",
        "document_count": document_count,
        "chunk_count": chunk_count,
        "expires_in_minutes": settings.session_ttl_minutes,
    }


@router.get("/status")
async def session_status(request: Request, response: Response):
    """Return non-sensitive status for the caller's session without exposing tokens."""
    session = session_store.get_session(get_session_token(request), touch=True)
    if session is None:
        return {
            "active": False,
            "document_count": 0,
            "chunk_count": 0,
            "expires_in_minutes": settings.session_ttl_minutes,
        }

    set_session_cookie(response, request, session.token)
    with session.lock:
        document_count = len(session.documents)
        chunk_count = len(session.chunks)

    return {
        "active": True,
        "document_count": document_count,
        "chunk_count": chunk_count,
        "expires_in_minutes": settings.session_ttl_minutes,
    }


@router.delete("/me")
async def delete_my_data(request: Request, response: Response):
    """Delete all documents, chunks, embeddings, indexes, and session state for this user."""
    token = get_session_token(request)
    deleted = session_store.delete_session(token)
    clear_session_cookie(response, request)

    return {
        "deleted": deleted,
        "message": "All session data has been deleted.",
    }
