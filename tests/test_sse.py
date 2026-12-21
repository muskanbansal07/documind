from documind.sse import format_event

def test_format_event_shape():
    result = format_event("token", "Hi")
    assert result == 'event: token\ndata: "Hi"\n\n'


def test_format_event_keeps_newlines_inside_data():
    result = format_event("token", "line one\n\nline two")
    assert result.count("\n\n") == 1
    assert result.endswith("\n\n")