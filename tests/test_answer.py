import pytest
import json
from unittest.mock import Mock

from documind.answer import validate_citations, Source, answer, Answer, REFUSAL, extract_cited_ids, answer_stream
from documind.sse import parse_events


def test_validate_citations_drps_invalid_and_duplicate_ids(make_chunk):
    chunks = [
        make_chunk(101, 1, "a"),
        make_chunk(102, 2, "b"),
        make_chunk(103, 2, "c"),
        make_chunk(104, 4, "d"),
    ]

    result = validate_citations([2, 2, 5], chunks)

    assert result == [Source(document="guide.pdf", page=2)]


def test_validate_citations_keeps_first_and_last_ids(make_chunk):
    chunks = [
        make_chunk(101, 1, "a"),
        make_chunk(102, 2, "b"),
        make_chunk(103, 2, "c"),
        make_chunk(104, 4, "d"),
    ]

    result = validate_citations([1, 4], chunks)

    assert result == [Source(document="guide.pdf", page=1), Source(document="guide.pdf", page=4)]


@pytest.mark.parametrize(
        "bad_id", 
        [
            0,
            -1,
        ]
)
def test_validate_citations_drops_zero_and_negative_ids_with_warning(bad_id, caplog, make_chunk):
    chunks = [
            make_chunk(101, 1, "a"),
            make_chunk(102, 2, "b"),
            make_chunk(103, 2, "c"),
            make_chunk(104, 4, "d"),
        ]
    result = validate_citations([bad_id], chunks)
    assert result == []
    assert str(bad_id) in caplog.text


def test_answer_refuses_without_calling_gemini_when_no_chunks(monkeypatch):
    monkeypatch.setattr("documind.answer.hybrid_retrieve", lambda conn, client, question, k: [])

    client = Mock()
    result = answer(conn=None, client=client, model="fake-model", question="What is the capital of France?")

    assert result == Answer(answer=REFUSAL, sources=[], refused=True)
    client.models.generate_content.assert_not_called()


def test_answer_returns_answer_with_cited_pages(monkeypatch, make_chunk):
    chunks = [
        make_chunk(10, 2, "Books may be borrowed for 14 days."),
        make_chunk(42, 4, "No food in the reading room.")
    ]

    monkeypatch.setattr("documind.answer.hybrid_retrieve", lambda conn, client, question, k: chunks)

    client = Mock()
    client.models.generate_content.return_value = Mock(text='{"answerable": true, "answer": "14 days.", "cited_ids": [1]}')

    result = answer(conn=None, client=client, model="fake-model", question="How long can I borrow?")

    assert result == Answer(answer="14 days.", sources=[Source(document="guide.pdf", page=2)], refused=False)

    client.models.generate_content.assert_called_once()


def test_answer_refuses_when_all_citations_are_invented(monkeypatch, make_chunk, caplog):
    chunk = make_chunk(10, 2, "Books may be borrowed for 14 days.")
    monkeypatch.setattr("documind.answer.hybrid_retrieve", lambda conn, client, question, k: [chunk])
    
    client = Mock()
    client.models.generate_content.return_value = Mock(text='{"answerable": true, "answer": "The library is open 9 AM to 8 PM.", "cited_ids": [7]}')

    result = answer(conn=None, client=client, model="fake-model", question="How long can I borrow?")

    assert result == Answer(answer=REFUSAL, sources=[], refused=True)
    assert "No valid citations" in caplog.text


def test_answer_returns_refusal_with_no_sources_when_model_refuses(monkeypatch, make_chunk):
    chunk = make_chunk(10, 2, "Books may be borrowed for 14 days.")
    monkeypatch.setattr("documind.answer.hybrid_retrieve", lambda conn, client, question, k: [chunk])
    
    client = Mock()
    client.models.generate_content.return_value = Mock(text=json.dumps({"answerable": False, "answer": REFUSAL, "cited_ids": [1]}))

    result = answer(conn=None, client=client, model="fake-model", question="How long can I borrow?")

    assert result == Answer(answer=REFUSAL, sources=[], refused=True)


def test_answer_refuses_when_model_says_not_answerable_in_its_own_words(monkeypatch, make_chunk):
    chunk = make_chunk(10, 2, "Books may be borrowed for 14 days.")
    monkeypatch.setattr("documind.answer.hybrid_retrieve", lambda conn, client, question, k: [chunk])
    
    client = Mock()
    client.models.generate_content.return_value = Mock(text=json.dumps({"answerable": False, "answer": "The sources do not mention pets.", "cited_ids": [1]}))

    result = answer(conn=None, client=client, model="fake-model", question="Can I bring my dog?")

    assert result == Answer(answer=REFUSAL, sources=[], refused=True)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Renew twice [1][3].", [1, 3]),
        ("No markers here.", []),
        ("Fee is 10 [2]. Pay at desk [2].", [2, 2]),
        ("See [12].", [12]),
        ("Ignore [a] and [ ].", [])
    ],
    ids=["two_markers", "no_marker", "same_markers", "two_digit_marker", "wrong_markers"]
)
def test_extract_cited_ids(text, expected):
    result = extract_cited_ids(text)
    assert result == expected


def test_answer_stream_sends_tokens_then_sources(monkeypatch, make_chunk):
    chunks = [
        make_chunk(10, 2, "Books may be borrowed for 14 days."),
        make_chunk(42, 4, "No food in the reading room.")
    ]

    monkeypatch.setattr("documind.answer.hybrid_retrieve", lambda conn, client, question, k: chunks)

    client = Mock()
    client.models.generate_content_stream.return_value = [Mock(text="Borrow for"), Mock(text=None), Mock(text=" 14 days [1].")]

    body = "".join(answer_stream(conn=None, client=client, model="fake-model", question="How long can I borrow?"))
    events = parse_events(body)

    assert events == [("token", "Borrow for"), ("token", " 14 days [1]."), ("sources", [{"document": "guide.pdf", "page": 2}]), ("done", {})]


def test_answer_stream_refuses_when_model_refuses(monkeypatch, make_chunk):
    chunks = [
        make_chunk(10, 2, "Books may be borrowed for 14 days."),
        make_chunk(42, 4, "No food in the reading room.")
    ]

    monkeypatch.setattr("documind.answer.hybrid_retrieve", lambda conn, client, question, k: chunks)

    client = Mock()
    client.models.generate_content_stream.return_value = [Mock(text= REFUSAL)]

    body = "".join(answer_stream(conn=None, client=client, model="fake-model", question="How long can I borrow?"))
    events = parse_events(body)

    assert events == [("token", REFUSAL), ("refused", {"answer": REFUSAL}), ("done", {})]


def test_answer_stream_refuses_when_citations_invalid(monkeypatch, make_chunk):
    chunks = [
        make_chunk(10, 2, "Books may be borrowed for 14 days."),
        make_chunk(42, 4, "No food in the reading room.")
    ]

    monkeypatch.setattr("documind.answer.hybrid_retrieve", lambda conn, client, question, k: chunks)

    client = Mock()
    client.models.generate_content_stream.return_value = [Mock(text="Open 24 hours [7].")]

    body = "".join(answer_stream(conn=None, client=client, model="fake-model", question="How long can I borrow?"))
    events = parse_events(body)

    assert events == [("token", "Open 24 hours [7]."), ("refused", {"answer": REFUSAL}), ("done", {})]
