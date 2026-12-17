from unittest.mock import Mock
import numpy as np

import pytest

from documind.retrieve import search_chunks, keyword_search, retrieve, RetrievedChunk, hybrid_retrieve


def test_search_chunks_builds_retrieved_chunk_with_score():
    conn = Mock()
    conn.execute.return_value.fetchall.return_value = [(7, "guide.pdf", 2, "Books may be borrowed for 14 days.", 0.25)]

    result = search_chunks(conn, query_vector=[0.1, 0.2], k=5)

    assert result == [RetrievedChunk(chunk_id=7, filename="guide.pdf", page_number=2, content="Books may be borrowed for 14 days.", score=0.75)]


def test_search_chunks_drops_chunks_below_min_score():
    conn = Mock()
    conn.execute.return_value.fetchall.return_value = [(1, "guide.pdf", 1, "Food and drinks are strictly prohibited within premises.", 0.25), (2, "guide.pdf", 2, "Books may be borrowed for 14 days.", 0.75)]

    result = search_chunks(conn, query_vector=[0.1, 0.2], k=5, min_score=0.5)

    assert [c.chunk_id for c in result] == [1]


@pytest.mark.parametrize(
        "k",
        [
            0,
            -1
        ]
)
def test_search_chunks_rejects_k_below_1(k):
    with pytest.raises(ValueError, match="k must be >= 1"):
        search_chunks(Mock(), [0.1], k=k)


def test_retrieve_embeds_question_as_query_and_normalizes(monkeypatch):
    calls = []
    def fake_embed(client, texts, task_type):
        calls.append((texts, task_type))
        return np.array([[3.0, 4.0]])
    monkeypatch.setattr("documind.retrieve.embed_texts", fake_embed)
    conn = Mock()
    conn.execute.return_value.fetchall.return_value = []
    retrieve(conn, client=None, question="How long can I borrow?", k=3)
    assert calls == [(["How long can I borrow?"], "RETRIEVAL_QUERY")]
    params = conn.execute.call_args.args[1]
    assert params[2] == 3
    np.testing.assert_allclose(params[0], [0.6, 0.8])


def test_keyword_search_builds_retrieved_chunk_with_rank_score():
    conn = Mock()
    conn.execute.return_value.fetchall.return_value = [(5, "guide.pdf", 2, "The library Wi-Fi network is called CampusNet.", 0.1)]
    result = keyword_search(conn, "CampusNet", k=5)
    assert result == [RetrievedChunk(chunk_id=5, filename="guide.pdf", page_number=2, content="The library Wi-Fi network is called CampusNet.", score=0.1)]


def test_keyword_search_passes_query_and_k_in_order():
    conn = Mock()
    conn.execute.return_value.fetchall.return_value = []
    keyword_search(conn, "CampusNet", k=7)
    params = conn.execute.call_args.args[1]
    assert params == ("CampusNet", 7)


@pytest.mark.parametrize(
        "k",
        [
            0,
            -1
        ]
)
def test_keyword_search_rejects_k_below_1(k):
    with pytest.raises(ValueError, match="k must be >= 1"):
        search_chunks(Mock(), "CampusNet", k=k)


def test_hybrid_retrieve_ranks_chunk_in_both_lists_first(monkeypatch, make_chunk):
    c5 = make_chunk(5, 2, "CaampusNet wifi")
    c4 = make_chunk(4, 2, "printing costs")

    monkeypatch.setattr("documind.retrieve.retrieve", lambda conn, client, question, k, min_score: [c5, c4])

    monkeypatch.setattr("documind.retrieve.keyword_search", lambda conn, question, k: [c5])

    result = hybrid_retrieve(conn=None, client=None, question="How do I log in to CampusNet?")

    assert [chunk.chunk_id for chunk in result] == [5, 4]
    assert result[0].score == pytest.approx(2/61)


def test_hybrid_retrieve_match_rescues_chunk_dropped_by_vector_gate(monkeypatch, make_chunk):
    c5 = make_chunk(5, 2, "CampusNet wifi")

    monkeypatch.setattr("documind.retrieve.retrieve", lambda conn, client, question, k, min_score: [])
    
    monkeypatch.setattr("documind.retrieve.keyword_search", lambda conn, question, k: [c5])
    
    result = hybrid_retrieve(conn=None, client=None, question="What is CampusNet?")

    assert [chunk.chunk_id for chunk in result] == [5]


def test_hybrid_retrieve_returns_empty_when_both_searches_find_nothing(monkeypatch):
    monkeypatch.setattr("documind.retrieve.retrieve", lambda conn, client, question, k, min_score: [])
        
    monkeypatch.setattr("documind.retrieve.keyword_search", lambda conn, question, k: [])
        
    result = hybrid_retrieve(conn=None, client=None, question="What is the capital of France?")
    
    assert result == []


    


