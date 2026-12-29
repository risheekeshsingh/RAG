import asyncio
from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import httpx
from starlette.concurrency import run_in_threadpool

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.sessions import router as sessions_router
from app.core.config import settings
from app.services.embedding_service import warmup_embedding_model
from app.services.session_store import session_store

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


async def _session_cleanup_loop() -> None:
    """Periodically remove sessions inactive past the configured TTL."""
    while True:
        await asyncio.sleep(settings.session_cleanup_interval_seconds)
        session_store.cleanup_expired()


async def _preload_embeddings() -> None:
    """Warm up the local embedding model in the background so the first upload is fast."""
    try:
        await run_in_threadpool(warmup_embedding_model)
    except Exception as exc:
        logger.warning("Background embedding model preload skipped (%s)", type(exc).__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_task = asyncio.create_task(_session_cleanup_loop())
    preload_task = (
        asyncio.create_task(_preload_embeddings())
        if settings.preload_embedding_model
        else None
    )
    try:
        yield
    finally:
        cleanup_task.cancel()
        if preload_task is not None:
            preload_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass
        if preload_task is not None:
            try:
                await preload_task
            except asyncio.CancelledError:
                pass
        session_store.clear_all()


app = FastAPI(title="Private RAG System", lifespan=lifespan)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path not in {"/docs", "/redoc", "/openapi.json"}:
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
            "frame-ancestors 'none'; base-uri 'self'",
        )
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

app.include_router(documents_router)
app.include_router(sessions_router)
app.include_router(chat_router)


@app.get("/", include_in_schema=False)
async def serve_frontend():
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/health")
async def health():
    base_url = settings.ollama_base_url.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{base_url}/api/tags")
            response.raise_for_status()

        models = response.json().get("models", [])
        model_available = any(
            model.get("name") == settings.ollama_model
            or model.get("model") == settings.ollama_model
            for model in models
        )

        return {
            "app": "working",
            "ollama": "connected",
            "model": settings.ollama_model,
            "model_available": model_available
        }

    except Exception as exc:
        logger.warning(
            "Ollama health check failed (%s, base_url=%s)",
            type(exc).__name__,
            base_url,
        )
        return {
            "app": "working",
            "ollama": "disconnected",
            "model": settings.ollama_model,
            "model_available": False
        }
