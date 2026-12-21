"""Formats SSE Events."""

import json


def format_event(event: str, data) -> str:
    """Return one SSE event: its name, its data as JSON, and the blank line that ends it."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"