import pytest

from documind.answer import validate_citations, Source
from documind.retrieve import RetrievedChunk


def make_chunk(chunk_id, page, content):
    return RetrievedChunk(chunk_id=chunk_id, filename="guide.pdf", page_number=page, content=content, score=0.9)


def test_validate_citations_drps_invalid_and_duplicate_ids():
    chunks = [
        make_chunk(101, 1, "a"),
        make_chunk(102, 2, "b"),
        make_chunk(103, 2, "c"),
        make_chunk(104, 4, "d"),
    ]

    result = validate_citations([2, 2, 5], chunks)

    assert result == [Source(document="guide.pdf", page=2)]


def test_validate_citations_keeps_first_and_last_ids():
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
def test_validate_citations_drops_zero_and_negative_ids_with_warning(bad_id, caplog):
    chunks = [
            make_chunk(101, 1, "a"),
            make_chunk(102, 2, "b"),
            make_chunk(103, 2, "c"),
            make_chunk(104, 4, "d"),
        ]
    result = validate_citations([bad_id], chunks)
    assert result == []
    assert str(bad_id) in caplog.text
