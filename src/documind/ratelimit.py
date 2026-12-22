import time


class FixedWindowLimiter:
    def __init__(self, limit: int, window_seconds: float, clock=time.monotonic):
        self._limit = limit
        self._window_seconds = window_seconds
        self._clock = clock
        self._windows = {}

    def allow(self, key: str) -> bool:
        now = self._clock()
        start, count = self._windows.get(key, (now, 0))

        if now - start >= self._window_seconds:
            start, count = now, 0

        if count >= self._limit:
            return False
        
        self._windows[key] = start, count + 1
        return True