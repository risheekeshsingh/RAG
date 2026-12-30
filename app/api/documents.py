import logging
import time
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.api.session_utils import get_session_token, set_session_cookie
from app.core.config import settings
from app.services.chunker import chunk_document
from app.services.document_parser import (
    DocumentLimitError,
    DocumentProcessingError,
    InvalidDocumentError,
    OCRUnavailableError,
    UnsupportedFileTypeError,
    extract_document,
    sanitize_filename,
    validate_extension,
)
from app.services.embedding_service import (
    embed_query,
    embed_texts,
    get_last_model_load_seconds,
    is_embedding_model_loaded,
)
from app.services.session_store import DocumentRecord, session_store
from app.services.vector_store import (
    add_document_to_session,
    remove_document_from_session,
    search_session,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(
        default=settings.search_default_top_k,
        ge=1,
        le=settings.search_max_top_k,
    )


def _index_uploaded_document(
    extracted: list[dict],
    safe_name: str,
) -> tuple[DocumentRecord, list, object, dict[str, float]]:
    """Chunk and embed extracted document text (runs in a worker thread)."""
    document_id = uuid4().hex
    was_loaded = is_embedding_model_loaded()

    t_chunk0 = time.perf_counter()
    chunks = chunk_document(
        extracted,
        document_id=document_id,
        filename=safe_name,
    )
    chunk_s = time.perf_counter() - t_chunk0

    t_embed0 = time.perf_counter()
    embeddings = embed_texts([chunk.text for chunk in chunks])
    embed_s = time.perf_counter() - t_embed0
    model_load_s = (
        get_last_model_load_seconds()
        if not was_loaded and is_embedding_model_loaded()
        else 0.0
    )

    document = DocumentRecord(
        document_id=document_id,
        filename=safe_name,
        pages_or_slides=len(extracted),
        chunk_count=len(chunks),
    )
    timings = {
        "model_load_s": model_load_s,
        "chunk_s": chunk_s,
        "embed_s": embed_s,
    }
    return document, chunks, embeddings, timings


@router.post("/upload")
async def upload_document(
    request: Request,
    response: Response,
    filename: str = Query(..., description="Original filename (.pdf, .docx, or .pptx)"),
):
    try:
        safe_name = sanitize_filename(filename)
        validate_extension(safe_name)
    except InvalidDocumentError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except UnsupportedFileTypeError as error:
        raise HTTPException(status_code=415, detail=str(error))

    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("multipart/form-data"):
        raise HTTPException(
            status_code=415,
            detail=(
                "Upload must send raw file bytes (application/octet-stream), "
                "not multipart/form-data."
            ),
        )

    max_upload_bytes = settings.max_upload_bytes

    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_size = int(content_length)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.")

        if declared_size < 0:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.")

        if declared_size > max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File size must not exceed {settings.max_upload_mb} MB.",
            )

    file_bytes = bytearray()
    total_started = time.perf_counter()

    try:
        t_recv0 = time.perf_counter()
        async for chunk in request.stream():
            file_bytes.extend(chunk)

            if len(file_bytes) > max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File size must not exceed {settings.max_upload_mb} MB.",
                )

        if not file_bytes:
            raise HTTPException(status_code=400, detail="Empty file.")

        payload_bytes = len(file_bytes)
        receive_s = time.perf_counter() - t_recv0

        # Pass bytearray directly to avoid duplicating up to 20 MB in RAM.
        t_extract0 = time.perf_counter()
        extracted = await run_in_threadpool(extract_document, file_bytes, safe_name)
        extract_s = time.perf_counter() - t_extract0
        file_bytes.clear()

        document, chunks, embeddings, idx_timings = await run_in_threadpool(
            _index_uploaded_document,
            extracted,
            safe_name,
        )

        # Look up or create the session only after validation/processing succeeds.
        incoming_token = get_session_token(request)
        session, _ = session_store.get_or_create_session(incoming_token)

        t_faiss0 = time.perf_counter()
        await run_in_threadpool(
            add_document_to_session,
            session,
            document,
            chunks,
            embeddings,
        )
        faiss_s = time.perf_counter() - t_faiss0
        total_s = time.perf_counter() - total_started
        set_session_cookie(response, request, session.token)

        # Log numeric performance metrics only (never filenames or document text).
        logger.info(
            "Upload indexed: bytes=%d pages=%d chunks=%d recv=%.3fs extract=%.3fs "
            "model_load=%.3fs chunk=%.3fs embed=%.3fs faiss=%.3fs total=%.3fs",
            payload_bytes,
            len(extracted),
            document.chunk_count,
            receive_s,
            extract_s,
            idx_timings["model_load_s"],
            idx_timings["chunk_s"],
            idx_timings["embed_s"],
            faiss_s,
            total_s,
        )

        return {
            "document_id": document.document_id,
            "filename": safe_name,
            "pages_or_slides": len(extracted),
            "chunk_count": document.chunk_count,
            "content": extracted,
        }

    except HTTPException:
        raise
    except DocumentLimitError as error:
        raise HTTPException(status_code=413, detail=str(error))
    except UnsupportedFileTypeError as error:
        raise HTTPException(status_code=415, detail=str(error))
    except InvalidDocumentError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except OCRUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except DocumentProcessingError as error:
        raise HTTPException(status_code=500, detail=str(error))
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the document.",
        )
    finally:
        file_bytes.clear()


@router.get("")
async def list_documents(request: Request, response: Response):
    """List documents belonging strictly to the current session."""
    session = session_store.get_session(get_session_token(request), touch=True)
    if session is None:
        return {"count": 0, "documents": []}

    set_session_cookie(response, request, session.token)
    with session.lock:
        docs = [
            {
                "document_id": doc.document_id,
                "filename": doc.filename,
                "pages_or_slides": doc.pages_or_slides,
                "chunk_count": doc.chunk_count,
                "uploaded_at": doc.uploaded_at,
            }
            for doc in session.documents.values()
        ]
    return {"count": len(docs), "documents": docs}


@router.post("/search")
async def search_documents(
    body: SearchRequest,
    request: Request,
    response: Response,
):
    """Search only the current session's in-memory FAISS index."""
    cleaned_query = body.query.strip()
    if not cleaned_query:
        raise HTTPException(status_code=400, detail="Search query cannot be empty.")

    session = session_store.get_session(get_session_token(request), touch=True)
    if session is None:
        return {"query": cleaned_query, "count": 0, "results": []}

    set_session_cookie(response, request, session.token)

    try:
        query_embedding = await run_in_threadpool(embed_query, cleaned_query)
        results = await run_in_threadpool(
            search_session,
            session,
            query_embedding,
            top_k=body.top_k,
            query_text=cleaned_query,
        )
        return {
            "query": cleaned_query,
            "count": len(results),
            "results": results,
        }
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while searching documents.",
        )


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    request: Request,
    response: Response,
):
    """Delete one document from the current session and rebuild its FAISS index."""
    session = session_store.get_session(get_session_token(request), touch=True)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found in the current session.",
        )

    removed = await run_in_threadpool(
        remove_document_from_session,
        session,
        document_id,
    )
    if not removed:
        raise HTTPException(
            status_code=404,
            detail="Document not found in the current session.",
        )

    set_session_cookie(response, request, session.token)
    with session.lock:
        remaining_docs = len(session.documents)
        remaining_chunks = len(session.chunks)

    return {
        "deleted": True,
        "document_id": document_id,
        "remaining_documents": remaining_docs,
        "remaining_chunks": remaining_chunks,
    }
