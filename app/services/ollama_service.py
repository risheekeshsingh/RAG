from collections.abc import AsyncIterator
import json
import logging
import time

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


class OllamaServiceError(Exception):
    """Raised when local Ollama is unreachable, times out, or returns an error."""


def _build_timeout() -> httpx.Timeout:
    return httpx.Timeout(
        connect=20.0,
        read=float(settings.ollama_timeout_seconds),
        write=20.0,
        pool=20.0,
    )


def _format_http_status_error(status_code: int) -> str:
    if status_code == 404:
        return (
            f"The configured local Ollama model '{settings.ollama_model}' was not found. "
            "Verify it is installed locally."
        )
    return "Local Ollama returned an error while processing the request."


async def stream_chat(messages: list[dict[str, str]]) -> AsyncIterator[str]:
    """Stream generated tokens from the local Ollama /api/chat endpoint."""
    base_url = settings.ollama_base_url.rstrip("/")
    url = f"{base_url}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": 0.0, "num_ctx": settings.ollama_num_ctx},
    }
    started = time.monotonic()

    try:
        # trust_env=False prevents system/VPN proxy settings from intercepting localhost Ollama.
        async with httpx.AsyncClient(timeout=_build_timeout(), trust_env=False) as client:
            async with client.stream("POST", url, json=payload) as response:
                if response.status_code >= 400:
                    logger.warning(
                        "Ollama stream /api/chat returned HTTP %s (model=%s, elapsed=%.2fs)",
                        response.status_code,
                        settings.ollama_model,
                        time.monotonic() - started,
                    )
                    raise OllamaServiceError(_format_http_status_error(response.status_code))

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if event.get("error"):
                        logger.warning(
                            "Ollama stream /api/chat reported error event (model=%s, elapsed=%.2fs)",
                            settings.ollama_model,
                            time.monotonic() - started,
                        )
                        raise OllamaServiceError(
                            "Local Ollama model reported a generation error."
                        )

                    message = event.get("message") or {}
                    token = message.get("content") or ""
                    if token:
                        yield token

                    if event.get("done"):
                        break

    except OllamaServiceError:
        raise
    except httpx.TimeoutException as exc:
        logger.warning(
            "Ollama stream /api/chat timed out (%s, model=%s, elapsed=%.2fs)",
            type(exc).__name__,
            settings.ollama_model,
            time.monotonic() - started,
        )
        raise OllamaServiceError(
            "Local Ollama timed out while generating a response. Please try again."
        )
    except httpx.ConnectError as exc:
        logger.warning(
            "Ollama stream /api/chat connection failed (%s, base_url=%s, elapsed=%.2fs)",
            type(exc).__name__,
            base_url,
            time.monotonic() - started,
        )
        raise OllamaServiceError(
            "Local Ollama service is unavailable. Make sure Ollama is running."
        )
    except httpx.HTTPError as exc:
        logger.warning(
            "Ollama stream /api/chat HTTP error (%s, model=%s, elapsed=%.2fs)",
            type(exc).__name__,
            settings.ollama_model,
            time.monotonic() - started,
        )
        raise OllamaServiceError(
            "Local Ollama service returned a network error. Please try again."
        )


async def generate_chat(
    messages: list[dict[str, str]],
    *,
    response_format: str | None = None,
) -> str:
    """Request a single non-streamed completion from local Ollama /api/chat."""
    base_url = settings.ollama_base_url.rstrip("/")
    url = f"{base_url}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.0, "num_ctx": settings.ollama_num_ctx},
    }
    if response_format is not None:
        payload["format"] = response_format
    started = time.monotonic()

    try:
        async with httpx.AsyncClient(timeout=_build_timeout(), trust_env=False) as client:
            response = await client.post(url, json=payload)
            if response.status_code >= 400:
                logger.warning(
                    "Ollama /api/chat returned HTTP %s (model=%s, elapsed=%.2fs)",
                    response.status_code,
                    settings.ollama_model,
                    time.monotonic() - started,
                )
                raise OllamaServiceError(_format_http_status_error(response.status_code))

            data = response.json()
            if data.get("error"):
                logger.warning(
                    "Ollama /api/chat reported error payload (model=%s, elapsed=%.2fs)",
                    settings.ollama_model,
                    time.monotonic() - started,
                )
                raise OllamaServiceError(
                    "Local Ollama model reported a generation error."
                )

            message = data.get("message") or {}
            return str(message.get("content") or "").strip()

    except OllamaServiceError:
        raise
    except httpx.TimeoutException as exc:
        logger.warning(
            "Ollama /api/chat timed out (%s, model=%s, elapsed=%.2fs)",
            type(exc).__name__,
            settings.ollama_model,
            time.monotonic() - started,
        )
        raise OllamaServiceError(
            "Local Ollama timed out while generating a response. Please try again."
        )
    except httpx.ConnectError as exc:
        logger.warning(
            "Ollama /api/chat connection failed (%s, base_url=%s, elapsed=%.2fs)",
            type(exc).__name__,
            base_url,
            time.monotonic() - started,
        )
        raise OllamaServiceError(
            "Local Ollama service is unavailable. Make sure Ollama is running."
        )
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning(
            "Ollama /api/chat failed (%s, model=%s, elapsed=%.2fs)",
            type(exc).__name__,
            settings.ollama_model,
            time.monotonic() - started,
        )
        raise OllamaServiceError(
            "Local Ollama service returned an invalid response. Please try again."
        )
