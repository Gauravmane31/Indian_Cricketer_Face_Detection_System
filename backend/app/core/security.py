"""Security headers middleware and input sanitization helpers."""

from __future__ import annotations

import re
from pathlib import PurePosixPath, PureWindowsPath

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]+")


def sanitize_filename(filename: str | None) -> str:
    """Strip directory traversal components and control characters from upload names."""
    if not filename:
        return "unnamed"
    # Handle both POSIX and Windows separators.
    base = PureWindowsPath(PurePosixPath(filename).name).name
    cleaned = _CONTROL_CHARS.sub("", base).strip()
    if not cleaned:
        return "unnamed"
    return cleaned[:120]


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Apply conservative local security and no-store privacy headers."""

    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        if request.url.path.startswith("/api/predict"):
            response.headers["Cache-Control"] = "no-store, private"
            response.headers["Pragma"] = "no-cache"
        return response
