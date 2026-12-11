"""API protection middleware: security headers, rate limiting, and optional API key guard."""

from __future__ import annotations

import collections
import threading
import time
from typing import Deque, Dict

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import API_RATE_LIMIT_PER_MINUTE, OPTIONAL_API_KEY


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP 60-second sliding-window rate limiter."""

    def __init__(self, max_requests_per_minute: int = API_RATE_LIMIT_PER_MINUTE) -> None:
        self._limit = max(10, int(max_requests_per_minute))
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = collections.defaultdict(collections.deque)

    def check(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._buckets[client_key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self._limit:
                return False, 0
            q.append(now)
            return True, self._limit - len(q)


_rate_limiter = SlidingWindowRateLimiter()


class SecurityAndProtectionMiddleware(BaseHTTPMiddleware):
    """Adds hardened HTTP security headers, optional X-API-Key verification, and rate limiting."""

    async def dispatch(self, request: Request, call_next):
        path = request.url.path

        # Optional API key enforcement (only active when AEGISQ_API_KEY env var is configured)
        if OPTIONAL_API_KEY and path.startswith("/api/") and path != "/api/health":
            provided = request.headers.get("X-API-Key", "")
            if provided != OPTIONAL_API_KEY:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Missing or invalid X-API-Key header."},
                )

        # Rate limit write/compute endpoints while keeping health checks fast
        client_ip = request.client.host if request.client else "local"
        allowed, remaining = _rate_limiter.check(client_ip)
        if not allowed and path.startswith("/api/"):
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please wait before submitting more requests."},
            )

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
