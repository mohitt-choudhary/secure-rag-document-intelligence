from collections import defaultdict, deque
import threading
import time

from fastapi import Depends, Request

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.exceptions import RateLimitError
from app.models.user import User


class SlidingWindowRateLimiter:
    """Thread-safe bounded sliding-window rate limiter with expired-bucket eviction."""

    def __init__(self, max_buckets: int = 10000) -> None:
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self.max_buckets = max_buckets

    def check(
        self,
        key: str,
        *,
        limit: int,
        window_seconds: int = 60,
        max_buckets: int | None = None,
    ) -> None:
        now = time.monotonic()
        cutoff = now - window_seconds
        cap = max_buckets or self.max_buckets

        with self._lock:
            if key not in self._buckets and len(self._buckets) >= cap:
                self._evict_locked(cutoff=cutoff, cap=cap)

            entries = self._buckets[key]
            while entries and entries[0] <= cutoff:
                entries.popleft()
            if len(entries) >= limit:
                raise RateLimitError("Too many requests; please wait a moment and try again")
            entries.append(now)

    def _evict_locked(self, *, cutoff: float, cap: int) -> None:
        # First purge expired/empty buckets
        expired_keys = []
        for k, q in self._buckets.items():
            while q and q[0] <= cutoff:
                q.popleft()
            if not q:
                expired_keys.append(k)
        for k in expired_keys:
            del self._buckets[k]

        # If still at/over capacity, drop oldest inserted buckets
        while len(self._buckets) >= cap:
            oldest_key = next(iter(self._buckets))
            del self._buckets[oldest_key]

    def bucket_count(self) -> int:
        with self._lock:
            return len(self._buckets)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


rate_limiter = SlidingWindowRateLimiter()


_TRUSTED_LOOPBACK_PEERS = frozenset({"127.0.0.1", "::1"})


def extract_client_ip(request: Request, *, trust_proxy_headers: bool) -> str:
    """Resolve client IP, trusting forwarding headers only from loopback proxies when enabled."""
    peer_host = request.client.host if request.client else "unknown"
    if trust_proxy_headers and peer_host in _TRUSTED_LOOPBACK_PEERS:
        cf_ip = request.headers.get("cf-connecting-ip", "").strip()
        if cf_ip:
            return cf_ip
        forwarded = request.headers.get("x-forwarded-for", "")
        parts = [part.strip() for part in forwarded.split(",") if part.strip()]
        if parts:
            # Prefer the rightmost proxy-appended address rather than client-supplied leftmost entry
            return parts[-1]
    return peer_host


def _ip_key(request: Request, bucket: str, settings: Settings) -> str:
    ip = extract_client_ip(request, trust_proxy_headers=settings.trust_proxy_headers)
    return f"{bucket}:ip:{ip}"


def limit_auth_requests(request: Request, settings: Settings = Depends(get_settings)) -> None:
    if settings.rate_limit_enabled:
        rate_limiter.check(
            _ip_key(request, "auth", settings),
            limit=settings.rate_limit_auth_per_minute,
            max_buckets=settings.rate_limit_max_buckets,
        )


def limit_upload_requests(
    request: Request,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> None:
    if settings.rate_limit_enabled:
        rate_limiter.check(
            _ip_key(request, "upload", settings),
            limit=settings.rate_limit_upload_per_minute,
            max_buckets=settings.rate_limit_max_buckets,
        )
        rate_limiter.check(
            f"upload:user:{current_user.id}",
            limit=settings.rate_limit_upload_per_minute,
            max_buckets=settings.rate_limit_max_buckets,
        )


def limit_chat_requests(
    request: Request,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> None:
    if settings.rate_limit_enabled:
        rate_limiter.check(
            _ip_key(request, "chat", settings),
            limit=settings.rate_limit_chat_per_minute,
            max_buckets=settings.rate_limit_max_buckets,
        )
        rate_limiter.check(
            f"chat:user:{current_user.id}",
            limit=settings.rate_limit_chat_per_minute,
            max_buckets=settings.rate_limit_max_buckets,
        )
