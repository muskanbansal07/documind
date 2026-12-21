from documind.sse import format_event, parse_events

def test_format_event_shape():
    result = format_event("token", "Hi")
    assert result == 'event: token\ndata: "Hi"\n\n'


def test_format_event_keeps_newlines_inside_data():
    result = format_event("token", "line one\n\nline two")
    assert result.count("\n\n") == 1
    assert result.endswith("\n\n")


def test_parse_events_round_trip():
    body = format_event("token", "Hi") + format_event("done", {})
    result = parse_events(body)
    assert result == [("token", "Hi"), ("done", {})]