"""Formats SSE Events."""

import json


def format_event(event: str, data) -> str:
    """Return one SSE event: its name, its data as JSON, and the blank line that ends it."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def parse_events(text: str) -> list[tuple[str, object]]:
    """Split an SSE body back into (event, data) pairs; the reverse of format_event."""
    events = []
    pieces = text.split("\n\n")

    for piece in pieces:
        if not piece:
            continue

        event_line, data_line = piece.split("\n")
        name = event_line.removeprefix("event: ")
        data = json.loads(data_line.removeprefix("data: "))

        events.append((name, data))
    return events