from fastapi import Request, Response

from app.core.config import settings


def is_secure_request(request: Request) -> bool:
    """Return True on HTTPS (Secure cookie) and False on local HTTP development."""
    if settings.session_cookie_secure is not None:
        return settings.session_cookie_secure

    if request.url.scheme.lower() == "https":
        return True

    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    if forwarded_proto:
        first_proto = forwarded_proto.split(",")[0].strip().lower()
        return first_proto == "https"

    return False


def get_session_token(request: Request) -> str | None:
    """Read the opaque session token from the HttpOnly cookie."""
    return request.cookies.get(settings.session_cookie_name)


def set_session_cookie(response: Response, request: Request, token: str) -> None:
    """Attach the session token cookie with strict privacy and security attributes."""
    response.set_cookie(
        key=settings.session_cookie_name,
        value=token,
        max_age=settings.session_ttl_seconds,
        httponly=True,
        samesite="strict",
        secure=is_secure_request(request),
        path="/",
    )


def clear_session_cookie(response: Response, request: Request) -> None:
    """Clear the session cookie from the client browser."""
    response.delete_cookie(
        key=settings.session_cookie_name,
        httponly=True,
        samesite="strict",
        secure=is_secure_request(request),
        path="/",
    )
