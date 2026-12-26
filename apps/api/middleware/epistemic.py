"""HTTP response header middleware stamping EnterMol provenance and BAR_INCREMENT=0 lock."""
from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from entermol import __version__


class EpistemicHeaderMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        response = await call_next(request)
        response.headers["X-EnterMol-Version"] = __version__
        response.headers["X-EnterMol-Bar-Increment"] = "0"
        return response
