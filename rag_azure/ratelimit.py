"""A global sliding-window rate limit for POST /query.

It caps the total number of queries per minute, across all callers. The point is
a ceiling on model spend, not fairness between clients: a global counter cannot be
dodged by forging client-IP headers, and it needs no knowledge of the proxy in front.

State lives in process memory, so the limit applies per replica. The Bicep template
runs at most one replica, which makes it a true global limit there.
"""
import math
import threading
import time
from collections import deque
from collections.abc import Callable


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic):
        if limit < 0:
            raise ValueError("limit must be 0 (disabled) or positive")
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()  # FastAPI runs sync endpoints in a thread pool

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def acquire(self) -> int:
        """Count one request. Returns 0 if allowed, else the seconds to wait before retrying."""
        if not self.enabled:
            return 0
        with self._lock:
            now = self._clock()
            while self._hits and now - self._hits[0] >= self.window_s:
                self._hits.popleft()
            if len(self._hits) < self.limit:
                self._hits.append(now)
                return 0
            return max(1, math.ceil(self.window_s - (now - self._hits[0])))
