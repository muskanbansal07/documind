from documind.ratelimit import FixedWindowLimiter

def test_allows_up_to_limit_then_refuses():
    now = [0.0]
    clock = lambda: now[0]

    limiter = FixedWindowLimiter(limit=3, window_seconds=60, clock=clock)

    assert limiter.allow("a") is True
    assert limiter.allow("a") is True
    assert limiter.allow("a") is True
    assert limiter.allow("a") is False


def test_new_window_after_expiry():
    now = [0.0]
    clock = lambda: now[0]
    
    limiter = FixedWindowLimiter(limit=3, window_seconds=60, clock=clock)

    assert limiter.allow("a") is True
    assert limiter.allow("a") is True
    assert limiter.allow("a") is True
    assert limiter.allow("a") is False

    now[0] = 61
    assert limiter.allow("a") is True


def test_keys_are_counted_separately():
    now = [0.0]
    clock = lambda: now[0]
    
    limiter = FixedWindowLimiter(limit=3, window_seconds=60, clock=clock)

    assert limiter.allow("a") is True
    assert limiter.allow("a") is True
    assert limiter.allow("a") is True
    assert limiter.allow("a") is False
    assert limiter.allow("b") is True

