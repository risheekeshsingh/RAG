import json

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.api.session_utils import get_session_token, set_session_cookie
from app.core.config import settings
from app.services.embedding_service import embed_query
from app.services.ollama_service import OllamaServiceError, stream_chat
from app.services.rag_service import (
    InvalidSuggestedQuestionsError,
    NOT_FOUND_MESSAGE,
    build_citations,
    build_rag_messages,
    generate_suggested_questions,
    is_refusal_answer,
    summarize_session_document,
)
from app.services.session_store import session_store
from app.services.vector_store import search_session

router = APIRouter(prefix="/chat", tags=["Chat"])


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: list[str] | None = None
    top_k: int = Field(
        default=settings.rag_top_k,
        ge=1,
        le=settings.search_max_top_k,
    )


class SuggestedQuestionsRequest(BaseModel):
    document_ids: list[str] | None = None
    count: int = Field(default=5, ge=1, le=10)


def _ndjson_line(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


@router.post("/ask")
async def ask_question(body: AskRequest, request: Request):
    """Stream a grounded RAG answer using only the current session's vector store."""
    cleaned_question = body.question.strip()
    if not cleaned_question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    session = session_store.get_session(get_session_token(request), touch=True)

    async def refusal_stream(save_turn: bool):
        if save_turn and session is not None:
            session.add_chat_turn(cleaned_question, NOT_FOUND_MESSAGE)
            history_len = len(session.get_recent_history())
        else:
            history_len = 0

        yield _ndjson_line(
            {
                "type": "metadata",
                "citations": [],
                "retrieved_chunks": 0,
                "model": settings.ollama_model,
            }
        )
        yield _ndjson_line({"type": "token", "content": NOT_FOUND_MESSAGE})
        yield _ndjson_line(
            {
                "type": "done",
                "answer": NOT_FOUND_MESSAGE,
                "citations": [],
                "history_turns": history_len,
            }
        )

    if session is None:
        return StreamingResponse(
            refusal_stream(save_turn=False),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store"},
        )

    try:
        query_embedding = await run_in_threadpool(embed_query, cleaned_question)
        retrieved = await run_in_threadpool(
            search_session,
            session,
            query_embedding,
            top_k=body.top_k,
            document_ids=body.document_ids,
            query_text=cleaned_question,
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while searching documents.",
        )

    relevant_chunks = [
        chunk
        for chunk in retrieved
        if float(chunk.get("score", -1.0)) >= settings.rag_min_relevance_score
    ]

    if not relevant_chunks:
        stream_response = StreamingResponse(
            refusal_stream(save_turn=True),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store"},
        )
        set_session_cookie(stream_response, request, session.token)
        return stream_response

    citations = build_citations(relevant_chunks)
    history = session.get_recent_history()
    messages = build_rag_messages(cleaned_question, relevant_chunks, history)

    async def event_stream():
        yield _ndjson_line(
            {
                "type": "metadata",
                "citations": citations,
                "retrieved_chunks": len(relevant_chunks),
                "model": settings.ollama_model,
            }
        )

        collected: list[str] = []
        try:
            async for token in stream_chat(messages):
                collected.append(token)
                yield _ndjson_line({"type": "token", "content": token})
        except OllamaServiceError as error:
            yield _ndjson_line({"type": "error", "detail": str(error)})
            return
        except Exception:
            yield _ndjson_line(
                {
                    "type": "error",
                    "detail": "An unexpected error occurred while generating the answer.",
                }
            )
            return

        full_answer = "".join(collected).strip() or NOT_FOUND_MESSAGE
        final_citations = [] if is_refusal_answer(full_answer) else citations

        # Keep only the latest N turns strictly in RAM within this session.
        session.add_chat_turn(cleaned_question, full_answer)
        history_len = len(session.get_recent_history())

        yield _ndjson_line(
            {
                "type": "done",
                "answer": full_answer,
                "citations": final_citations,
                "history_turns": history_len,
            }
        )

    stream_response = StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store"},
    )
    set_session_cookie(stream_response, request, session.token)
    return stream_response


@router.post("/summarize/{document_id}")
async def summarize_document(
    document_id: str,
    request: Request,
    response: Response,
):
    """Summarize one document in the current session section by section."""
    session = session_store.get_session(get_session_token(request), touch=True)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found in the current session.",
        )

    try:
        summary_result = await summarize_session_document(session, document_id)
    except OllamaServiceError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while summarizing the document.",
        )

    if summary_result is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found in the current session.",
        )

    json_response = JSONResponse(
        content=summary_result,
        headers={"Cache-Control": "no-store"},
    )
    set_session_cookie(json_response, request, session.token)
    return json_response


@router.post("/suggested-questions")
async def suggested_questions(
    request: Request,
    body: SuggestedQuestionsRequest | None = None,
):
    """Generate 5 distinct suggested questions strictly from the current session's documents."""
    session = session_store.get_session(get_session_token(request), touch=True)
    if session is None:
        return JSONResponse(
            content={"count": 0, "questions": [], "documents": []},
            headers={"Cache-Control": "no-store"},
        )

    doc_ids = body.document_ids if body is not None else None
    count = body.count if body is not None else 5

    try:
        result = await generate_suggested_questions(
            session,
            document_ids=doc_ids,
            count=count,
        )
    except OllamaServiceError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except InvalidSuggestedQuestionsError:
        raise HTTPException(
            status_code=502,
            detail="Could not generate valid suggested questions. Please try again.",
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while generating suggested questions.",
        )

    json_response = JSONResponse(
        content=result,
        headers={"Cache-Control": "no-store"},
    )
    set_session_cookie(json_response, request, session.token)
    return json_response
